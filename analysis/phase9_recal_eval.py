r"""Phase 9: BatchNorm recalibration of all Core72 checkpoints + 27-mask re-evaluation.

Install in: E:\reliable_anylead_ecg\scripts\phase9_recal_eval.py
Run from:   E:\reliable_anylead_ecg

  python scripts\phase9_recal_eval.py --method erm          # 18 ERM runs first (main paper)
  python scripts\phase9_recal_eval.py                       # all remaining runs
  python scripts\phase9_recal_eval.py --summarize           # rebuild combined CSVs only

What it does for each run (weights are NEVER trained):
  1. loads outputs\core72\<method>\holdout_<fold>\seed_<seed>\best.pt (read-only);
  2. re-estimates BatchNorm running statistics from N training batches, inputs clipped to +/-CLIP;
  3. scores full-12 validation macro-AUPRC (for the record);
  4. evaluates the 27 fixed masks on the held-out test split, inputs clipped to +/-CLIP;
  5. writes per-class AP/AUROC for all 26 classes, plus float16 probabilities.

Output: outputs\core72_bnrecal\  (refuses to write inside outputs\core72).
Resumable: a run with done.json is skipped. Deterministic: seeded by the run's own seed.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from src.data.dataset import ECGItem, collate_variable_leads  # noqa: E402
from src.data.lead_masks import predefined_masks  # noqa: E402
from src.data.leads import LEAD_TO_ID, STANDARD_LEADS, lead_count_group  # noqa: E402
from src.evaluation.metrics import multilabel_metrics  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.factory import build_loaders, build_model, resolve_device  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

OUT = ROOT / "outputs" / "core72_bnrecal"
PROTECTED = (ROOT / "outputs" / "core72").resolve()
PROTOCOL = "bnrecal-clip-v1"


def make_masks() -> dict[str, tuple[int, ...]]:
    """Identical to evaluate_missing_leads_core72.make_masks (same seeds, same order)."""
    masks: dict[str, tuple[int, ...]] = {}
    for name, names in predefined_masks().items():
        masks[name] = tuple(sorted(LEAD_TO_ID[x] for x in names))
    for k in (1, 2, 3, 4, 6, 9, 11):
        choices = set(masks.values())
        for j in range(3):
            rng = random.Random(20261027 + k * 100 + j)
            ids = tuple(sorted(rng.sample(range(12), k)))
            attempts = 0
            while ids in choices:
                attempts += 1
                if attempts > 100:
                    raise RuntimeError("Unable to generate distinct masks.")
                ids = tuple(sorted(rng.sample(range(12), k)))
            choices.add(ids)
            masks[f"random_k{k:02d}_{j + 1:02d}"] = ids
    if len(masks) != 27:
        raise RuntimeError(f"Expected 27 masks, got {len(masks)}")
    return masks


class MaskedDataset(Dataset):
    def __init__(self, base, ids: tuple[int, ...]):
        self.base, self.ix = base, torch.tensor(ids, dtype=torch.long)
        self.n = len(ids)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        if not torch.equal(item.lead_ids, torch.arange(12, dtype=torch.long)):
            raise RuntimeError("Base dataset did not return the 12 canonical leads in order.")
        return ECGItem(signals=item.signals.index_select(0, self.ix), lead_ids=self.ix.clone(),
                       targets=item.targets, domain_id=item.domain_id,
                       lead_group_id=lead_count_group(self.n), patient_id=item.patient_id)


def safe(path: Path) -> Path:
    r = path.resolve()
    if r == PROTECTED or PROTECTED in r.parents:
        raise ValueError("Refusing to write inside outputs/core72")
    r.parent.mkdir(parents=True, exist_ok=True)
    return r


def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def recalibrate(model, loader, device, clip, n_batches):
    for m in bn_layers(model):
        m.reset_running_stats()
        m.momentum = None
    model.eval()
    for m in bn_layers(model):
        m.train()
    seen = 0
    for batch in loader:
        model(batch["signals"].to(device).clamp(-clip, clip), batch["lead_ids"].to(device),
              batch["lead_mask"].to(device))
        seen += 1
        if seen >= n_batches:
            break
    model.eval()
    return seen


@torch.inference_mode()
def predict(model, loader, device, clip):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        logits, _ = model(batch["signals"].to(device).clamp(-clip, clip),
                          batch["lead_ids"].to(device), batch["lead_mask"].to(device))
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Non-finite logits.")
        ys.append(batch["targets"].numpy())
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(ys).astype(np.int8), np.concatenate(ps)


def per_class_rows(y, p, inv_label, base):
    rows = []
    n = len(y)
    for c in range(y.shape[1]):
        pos = int(y[:, c].sum())
        row = dict(base, class_index=c, class_code=inv_label[c], n_records=n, positives=pos,
                   prevalence=pos / n, auprc=np.nan, auroc=np.nan)
        if 0 < pos < n:
            row["auprc"] = float(average_precision_score(y[:, c], p[:, c]))
            row["auroc"] = float(roc_auc_score(y[:, c], p[:, c]))
        row["gain_over_prevalence"] = row["auprc"] - row["prevalence"]
        rows.append(row)
    return rows


def run_one(cfg_path: Path, args, masks) -> None:
    cfg = load_config(str(cfg_path))
    if args.cache_dir:
        cfg["data"]["cache_dir"] = args.cache_dir
    method = cfg_path.name.split("__", 1)[0]
    fold = Path(cfg["data"]["manifest"]).stem.removeprefix("holdout_")
    seed = int(cfg["seed"])
    rdir = OUT / method / f"holdout_{fold}" / f"seed_{seed}"
    if (rdir / "done.json").exists():
        print(f"[skip] {method} {fold} {seed} (done)")
        return
    t0 = time.time()
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))
    train_loader, val_loader, test_loader, n_cls, _ = build_loaders(cfg)
    label_map = json.load(open(ROOT / cfg["data"]["label_map"], encoding="utf-8"))
    inv_label = {int(v): int(k) for k, v in label_map.items()}

    state = torch.load(ROOT / cfg["output_dir"] / "best.pt", map_location="cpu", weights_only=False)
    model = build_model(cfg, n_cls)
    model.load_state_dict(state["model"])
    model.to(device)
    saved_var_max = max(float(m.running_var.max()) for m in bn_layers(model))

    n = recalibrate(model, train_loader, device, args.clip, args.batches)
    yv, pv = predict(model, val_loader, device, args.clip)
    val_auprc = float(multilabel_metrics(yv, pv)["macro_auprc"])
    torch.save({"model": model.state_dict(), "source_checkpoint_epoch": int(state["epoch"]),
                "protocol": PROTOCOL, "clip": args.clip, "recal_batches": n},
               safe(rdir / "recal.pt"))

    base_ds = test_loader.dataset
    rows, probs, y_ref = [], {}, None
    for i, (mask_id, ids) in enumerate(masks.items(), 1):
        loader = DataLoader(MaskedDataset(base_ds, ids), batch_size=args.eval_batch_size,
                            shuffle=False, num_workers=0, collate_fn=collate_variable_leads,
                            pin_memory=(device.type == "cuda"))
        y, p = predict(model, loader, device, args.clip)
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y, y_ref):
            raise RuntimeError("Row order changed between masks.")
        probs[mask_id] = p.astype(np.float16)
        rows += per_class_rows(y, p, inv_label, dict(
            method=method, fold=fold, seed=seed, mask_id=mask_id,
            lead_names=",".join(STANDARD_LEADS[j] for j in ids), lead_count=len(ids)))
        print(f"   {method} {fold} {seed}: mask {i:2d}/27 {mask_id:20s} "
              f"({time.time() - t0:5.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(safe(rdir / "per_class.csv"), index=False)
    if not args.no_probs:
        np.savez_compressed(safe(rdir / "test_probs_float16.npz"), y_true=y_ref,
                            record_id=np.array(base_ds.manifest["record_id"].astype(str)), **probs)
    info = dict(protocol=PROTOCOL, method=method, fold=fold, seed=seed,
                source_best_epoch=int(state["epoch"]),
                original_val_macro_auprc=float(state["best_metric"]),
                recal_val_macro_auprc=val_auprc, recal_batches=n, clip=args.clip,
                saved_bn_var_max=saved_var_max,
                recal_bn_var_max=max(float(m.running_var.max()) for m in bn_layers(model)),
                val_prob_sd_median=float(np.median(pv.std(axis=0))),
                n_test=int(len(y_ref)), seconds=round(time.time() - t0, 1))
    json.dump(info, open(safe(rdir / "done.json"), "w"), indent=2)
    print(f"[done] {method} {fold} {seed}: val {info['original_val_macro_auprc']:.3f} -> "
          f"{val_auprc:.3f} in {info['seconds']:.0f}s")


def summarize() -> None:
    pcs = sorted(OUT.glob("*/holdout_*/seed_*/per_class.csv"))
    dones = sorted(OUT.glob("*/holdout_*/seed_*/done.json"))
    if pcs:
        pd.concat(map(pd.read_csv, pcs)).to_csv(safe(OUT / "per_class_run_recal.csv"), index=False)
    if dones:
        pd.DataFrame([json.load(open(f)) for f in dones]).to_csv(safe(OUT / "recal_runs.csv"), index=False)
    print(f"Summary: {len(dones)} completed runs -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["erm", "domain_dro", "lead_dro", "joint_dro"])
    ap.add_argument("--fold")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--clip", type=float, default=200.0)
    ap.add_argument("--batches", type=int, default=400)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-probs", action="store_true", help="Skip saving float16 probabilities.")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize()
        return
    masks = make_masks()
    order = {"erm": 0, "lead_dro": 1, "domain_dro": 2, "joint_dro": 3}
    cfgs = sorted((ROOT / "configs" / "core72").glob("*.yaml"),
                  key=lambda p: (order.get(p.name.split("__")[0], 9), p.name))
    for c in cfgs:
        m = c.name.split("__")[0]
        if args.method and m != args.method:
            continue
        if args.fold and f"holdout_{args.fold}__" not in c.name:
            continue
        if args.seed is not None and not c.stem.endswith(f"seed_{args.seed}"):
            continue
        run_one(c, args, masks)
        summarize()
    summarize()


if __name__ == "__main__":
    main()
