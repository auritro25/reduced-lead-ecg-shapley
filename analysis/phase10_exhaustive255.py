r"""Phase 10: exhaustive 255-subset evaluation of the 8 independent ECG channels.

Install in: E:\reliable_anylead_ecg\scripts\phase10_exhaustive255.py
Run from:   E:\reliable_anylead_ecg

  python scripts\phase10_exhaustive255.py                     # ERM, seed 42, all 6 folds
  python scripts\phase10_exhaustive255.py --seeds 42 123 2026 # all three seeds (~3x longer)
  python scripts\phase10_exhaustive255.py --summarize         # rebuild combined CSV only

Basis channels: I, II, V1, V2, V3, V4, V5, V6. The other four limb leads (III, aVR, aVL,
aVF) are linear combinations of I and II, so every subset of the 12 leads carries the
information of exactly one subset of these 8. All 2^8 - 1 = 255 non-empty subsets are
evaluated; each subset is presented to the model as those physical leads only.

Uses the BatchNorm-recalibrated weights from Phase 9 (outputs\core72_bnrecal\...\recal.pt)
and the same input clip (+/-200). No training. Held-out test split only.
Resumable at mask level: stop with Ctrl+C at any time and rerun the same command.
Output: outputs\exhaustive255\ (refuses to write inside outputs\core72).
"""
from __future__ import annotations

import argparse
import itertools
import json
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
from src.data.leads import STANDARD_LEADS, lead_count_group  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.factory import build_loaders, build_model, resolve_device  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

OUT = ROOT / "outputs" / "exhaustive255"
RECAL = ROOT / "outputs" / "core72_bnrecal"
PROTECTED = (ROOT / "outputs" / "core72").resolve()
BASIS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
BASIS_IDX = [STANDARD_LEADS.index(x) for x in BASIS]
COMMON5 = {270492004: "IAVB", 284470004: "PAC", 426783006: "NSR",
           713427006: "CRBBB", 733534002: "CLBBB"}
FOLDS = ["chapman_shaoxing", "cpsc2018", "cpsc_extra", "georgia", "ningbo", "ptbxl"]


def all_masks() -> list[tuple[str, tuple[int, ...]]]:
    out = []
    for code in range(1, 256):
        names = [BASIS[b] for b in range(8) if code >> b & 1]
        ids = tuple(sorted(STANDARD_LEADS.index(x) for x in names))
        out.append((f"b{code:03d}", ids))
    return out


class MaskedDataset(Dataset):
    def __init__(self, base, ids):
        self.base, self.ix, self.n = base, torch.tensor(ids, dtype=torch.long), len(ids)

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


@torch.inference_mode()
def predict(model, loader, device, clip):
    ys, ps = [], []
    for batch in loader:
        logits, _ = model(batch["signals"].to(device).clamp(-clip, clip),
                          batch["lead_ids"].to(device), batch["lead_mask"].to(device))
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Non-finite logits.")
        ys.append(batch["targets"].numpy())
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(ys).astype(np.int8), np.concatenate(ps)


def run_one(method: str, fold: str, seed: int, args, masks) -> None:
    cfg_path = ROOT / "configs" / "core72" / f"{method}__holdout_{fold}__seed_{seed}.yaml"
    cfg = load_config(str(cfg_path))
    if args.cache_dir:
        cfg["data"]["cache_dir"] = args.cache_dir
    rdir = OUT / method / f"holdout_{fold}" / f"seed_{seed}"
    if (rdir / "done.json").exists():
        print(f"[skip] {method} {fold} {seed} (done)")
        return
    recal_path = RECAL / method / f"holdout_{fold}" / f"seed_{seed}" / "recal.pt"
    if not recal_path.exists():
        raise FileNotFoundError(f"Run Phase 9 first; missing {recal_path}")

    t0 = time.time()
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))
    _, _, test_loader, n_cls, _ = build_loaders(cfg)
    base_ds = test_loader.dataset
    label_map = json.load(open(ROOT / cfg["data"]["label_map"], encoding="utf-8"))
    inv = {int(v): int(k) for k, v in label_map.items()}
    keep = [i for i in range(n_cls) if inv[i] in COMMON5]

    state = torch.load(recal_path, map_location="cpu", weights_only=False)
    clip = float(state.get("clip", args.clip))
    model = build_model(cfg, n_cls)
    model.load_state_dict(state["model"])
    model.to(device).eval()

    part = rdir / "per_class_partial.csv"
    done = set(pd.read_csv(part).mask_id) if part.exists() else set()
    y_ref = None
    for k, (mask_id, ids) in enumerate(masks, 1):
        if mask_id in done:
            continue
        loader = DataLoader(MaskedDataset(base_ds, ids), batch_size=args.eval_batch_size,
                            shuffle=False, num_workers=0, collate_fn=collate_variable_leads,
                            pin_memory=(device.type == "cuda"))
        y, p = predict(model, loader, device, clip)
        if y_ref is None:
            y_ref = y
            if not (rdir / "y_true.npz").exists():
                np.savez_compressed(safe(rdir / "y_true.npz"), y_true=y,
                                    record_id=np.array(base_ds.manifest["record_id"].astype(str)),
                                    class_index=np.array(keep))
        elif not np.array_equal(y, y_ref):
            raise RuntimeError("Row order changed between masks.")
        rows = []
        n = len(y)
        for c in range(n_cls):
            pos = int(y[:, c].sum())
            r = dict(method=method, fold=fold, seed=seed, mask_id=mask_id,
                     lead_names=",".join(STANDARD_LEADS[j] for j in ids), lead_count=len(ids),
                     class_index=c, class_code=inv[c], n_records=n, positives=pos,
                     prevalence=pos / n, auprc=np.nan, auroc=np.nan)
            if 0 < pos < n:
                r["auprc"] = float(average_precision_score(y[:, c], p[:, c]))
                r["auroc"] = float(roc_auc_score(y[:, c], p[:, c]))
            rows.append(r)
        pd.DataFrame(rows).to_csv(safe(part), mode="a", header=not part.exists(), index=False)
        if not args.no_probs:
            np.savez_compressed(safe(rdir / "probs" / f"{mask_id}.npz"),
                                p=p[:, keep].astype(np.float16))
        el = time.time() - t0
        print(f"   {method} {fold} {seed}: {k:3d}/255 {mask_id} "
              f"[{','.join(STANDARD_LEADS[j] for j in ids)}] ({el / 60:5.1f} min)", flush=True)

    df = pd.read_csv(part)
    if df.mask_id.nunique() != 255:
        raise RuntimeError(f"Expected 255 masks, found {df.mask_id.nunique()}")
    df.to_csv(safe(rdir / "per_class.csv"), index=False)
    json.dump(dict(method=method, fold=fold, seed=seed, clip=clip, n_test=int(len(base_ds)),
                   basis=BASIS, n_masks=255, minutes=round((time.time() - t0) / 60, 1)),
              open(safe(rdir / "done.json"), "w"), indent=2)
    print(f"[done] {method} {fold} {seed}")


def summarize() -> None:
    files = sorted(OUT.glob("*/holdout_*/seed_*/per_class.csv"))
    if files:
        pd.concat(map(pd.read_csv, files)).to_csv(safe(OUT / "exhaustive255_per_class.csv"), index=False)
    print(f"Summary: {len(files)} completed runs -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="erm", choices=["erm", "domain_dro", "lead_dro", "joint_dro"])
    ap.add_argument("--folds", nargs="*", default=FOLDS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--clip", type=float, default=200.0)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-probs", action="store_true", help="Skip saving 5-class float16 probabilities.")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize()
        return
    masks = all_masks()
    for seed in args.seeds:
        for fold in args.folds:
            run_one(args.method, fold, seed, args, masks)
            summarize()


if __name__ == "__main__":
    main()
