r"""Phase 11: confirmation retrain with the normalization failure fixed, then the 255-subset evaluation.

Install in: E:\reliable_anylead_ecg\scripts\phase11_clean_retrain.py
Run from:   E:\reliable_anylead_ecg

  python scripts\phase11_clean_retrain.py                          # ERM, seed 42, CPSC 2018 + PTB-XL
  python scripts\phase11_clean_retrain.py --folds cpsc2018          # one fold only
  python scripts\phase11_clean_retrain.py --summarize               # rebuild the combined CSVs only

The fix (no cache rebuild): every lead read from the existing cache is checked as it is loaded.
A lead is treated as MISSING if it is constant or if any normalized value exceeds +/-200
(about 3x the 99th percentile of per-lead maxima in every source); all remaining values are
clipped to +/-200. This removes the extreme values that corrupted BatchNorm. If every lead of a
record is invalid, the clipped leads are kept so the record still gets a prediction (counted in audit.json).

Training uses your train.py unchanged (same config, model, optimizer, epochs, seed); only the
data loading is wrapped. BatchNorm statistics are NOT re-estimated: a clean run should not need it.

Resume: the 255-subset evaluation resumes at mask level. Training restarts from scratch if it was
interrupted (train.py has no mid-training resume); a finished training is never repeated.
Output: outputs\clean_retrain\ (never writes inside outputs\core72).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import src.data.cached_dataset as cds  # noqa: E402
from src.data.dataset import ECGItem, collate_variable_leads  # noqa: E402
from src.data.leads import STANDARD_LEADS, lead_count_group  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.factory import build_loaders, build_model, resolve_device  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

OUT = ROOT / "outputs" / "clean_retrain"
PROTECTED = (ROOT / "outputs" / "core72").resolve()
BASIS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
COMMON5 = {270492004: "IAVB", 284470004: "PAC", 426783006: "NSR", 713427006: "CRBBB", 733534002: "CLBBB"}
CLIP = 200.0
_ORIG_GETITEM = cds.CachedECGDataset.__getitem__


# ------------------------------------------------------------------ the fix
def clean_item(item: ECGItem, clip: float = CLIP) -> tuple[ECGItem, bool]:
    """Drop constant or extreme leads, clip the rest. Returns (item, all_invalid_flag)."""
    x = item.signals
    valid = (x.abs().amax(dim=1) <= clip) & (x.std(dim=1) > 0)
    all_bad = not bool(valid.any())
    if not all_bad and not bool(valid.all()):
        x, ids = x[valid], item.lead_ids[valid]
    else:
        ids = item.lead_ids
    x = x.clamp(-clip, clip)
    return ECGItem(signals=x.contiguous(), lead_ids=ids.clone(), targets=item.targets, domain_id=item.domain_id,
                   lead_group_id=lead_count_group(int(len(ids))), patient_id=item.patient_id), all_bad


def _clean_getitem(self, idx):
    return clean_item(_ORIG_GETITEM(self, idx))[0]


def install_fix() -> None:
    cds.CachedECGDataset.__getitem__ = _clean_getitem


def safe(path: Path) -> Path:
    r = path.resolve()
    if r == PROTECTED or PROTECTED in r.parents:
        raise ValueError("Refusing to write inside outputs/core72")
    r.parent.mkdir(parents=True, exist_ok=True)
    return r


# ------------------------------------------------------------------ audit of the inputs (label-free)
def input_audit(ds, clip: float = CLIP, chunk: int = 512) -> dict:
    sig = ds._get_signals()
    rows = ds.manifest["cache_row"].astype(int).to_numpy()
    bad_leads = bad_recs = all_bad = 0
    for s in range(0, len(rows), chunk):
        x = np.asarray(sig[np.sort(rows[s:s + chunk])], dtype=np.float32)
        bad = (np.abs(x).max(axis=2) > clip) | (x.std(axis=2) == 0)
        bad_leads += int(bad.sum()); bad_recs += int(bad.any(axis=1).sum()); all_bad += int(bad.all(axis=1).sum())
    return dict(records=int(len(rows)), leads_marked_missing=bad_leads, records_with_missing_lead=bad_recs,
                records_all_leads_invalid=all_bad)


# ------------------------------------------------------------------ training (your train.py, unchanged)
def train_one(fold: str, seed: int, args) -> Path:
    src_cfg = ROOT / "configs" / "core72" / f"erm__holdout_{fold}__seed_{seed}.yaml"
    rdir = OUT / "erm" / f"holdout_{fold}" / f"seed_{seed}"
    if (rdir / "trained.json").exists():
        print(f"[skip training] {fold} {seed} (already trained)")
        return rdir
    cfg = yaml.safe_load(open(src_cfg, encoding="utf-8"))
    cfg["output_dir"] = str(safe(rdir / "x").parent)
    cfg.setdefault("training", {})["num_workers"] = 0     # workers would bypass the fix on Windows
    if args.cache_dir:
        cfg["data"]["cache_dir"] = args.cache_dir
    if args.epochs:
        cfg["training"]["epochs"] = int(args.epochs)       # for quick tests only
    cfg_path = safe(rdir / "config_clean.yaml")
    yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"), sort_keys=False)

    import train as train_script                           # your train.py in the project root
    t0 = time.time()
    old_argv = sys.argv
    sys.argv = ["train.py", "--config", str(cfg_path)]
    try:
        train_script.main()
    finally:
        sys.argv = old_argv
    if not (rdir / "best.pt").exists():
        raise RuntimeError("train.py finished without best.pt")
    json.dump(dict(fold=fold, seed=seed, minutes=round((time.time() - t0) / 60, 1), clip=CLIP),
              open(safe(rdir / "trained.json"), "w"), indent=2)
    return rdir


def checkpoint_audit(rdir: Path) -> dict:
    ck = torch.load(rdir / "best.pt", map_location="cpu", weights_only=False)
    bnvar = max(float(v.max()) for k, v in ck["model"].items() if k.endswith("running_var"))
    hist = json.load(open(rdir / "history.json"))
    vals = {int(e): float(h["val_metrics"]["macro_auprc"]) for e, h in hist.items()}
    trains = {int(e): float(h["train_metrics"]["macro_auprc"]) for e, h in hist.items()}
    best_epoch = max(vals, key=vals.get)
    return dict(best_epoch=best_epoch, best_val_macro_auprc=vals[best_epoch], val_by_epoch=vals,
                train_macro_auprc_by_epoch=trains, epochs_val_below_0p10=sum(v < 0.10 for v in vals.values()),
                bn_running_var_max=bnvar, functional=bool(vals[best_epoch] >= 0.20))


# ------------------------------------------------------------------ 255-subset evaluation with the same fix
def all_masks():
    out = [("full_12", tuple(range(12)))]
    for code in range(1, 256):
        names = [BASIS[b] for b in range(8) if code >> b & 1]
        out.append((f"b{code:03d}", tuple(sorted(STANDARD_LEADS.index(x) for x in names))))
    return out


class CleanMaskedDataset(Dataset):
    def __init__(self, base, ids):
        self.base, self.ix = base, torch.tensor(ids, dtype=torch.long)
        self.n_all_bad = 0

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = _ORIG_GETITEM(self.base, i)                   # 12 canonical leads, unmodified
        if not torch.equal(item.lead_ids, torch.arange(12, dtype=torch.long)):
            raise RuntimeError("Base dataset did not return the 12 canonical leads in order.")
        sub = ECGItem(signals=item.signals.index_select(0, self.ix), lead_ids=self.ix.clone(), targets=item.targets,
                      domain_id=item.domain_id, lead_group_id=lead_count_group(len(self.ix)), patient_id=item.patient_id)
        out, all_bad = clean_item(sub)
        self.n_all_bad += int(all_bad)
        return out


@torch.inference_mode()
def predict(model, loader, device):
    ys, ps = [], []
    for b in loader:
        logits, _ = model(b["signals"].to(device), b["lead_ids"].to(device), b["lead_mask"].to(device))
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Non-finite logits.")
        ys.append(b["targets"].numpy()); ps.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(ys).astype(np.int8), np.concatenate(ps)


def evaluate_one(fold: str, seed: int, rdir: Path, args) -> None:
    if (rdir / "done.json").exists():
        print(f"[skip eval] {fold} {seed} (done)")
        return
    cfg = load_config(str(rdir / "config_clean.yaml"))
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))
    train_loader, val_loader, test_loader, n_cls, _ = build_loaders(cfg)
    base = test_loader.dataset
    label_map = json.load(open(ROOT / cfg["data"]["label_map"], encoding="utf-8"))
    inv = {int(v): int(k) for k, v in label_map.items()}
    keep = [i for i in range(n_cls) if inv[i] in COMMON5]

    if not (rdir / "audit.json").exists():
        audit = checkpoint_audit(rdir)
        audit["inputs"] = {name: input_audit(dl.dataset) for name, dl in
                           (("train", train_loader), ("val", val_loader), ("test", test_loader))}
        json.dump(audit, open(safe(rdir / "audit.json"), "w"), indent=2)
        print(f"   audit: best val macro-AUPRC {audit['best_val_macro_auprc']:.3f} (epoch {audit['best_epoch']}), "
              f"max BN running variance {audit['bn_running_var_max']:.1f}, functional={audit['functional']}")

    model = build_model(cfg, n_cls)
    model.load_state_dict(torch.load(rdir / "best.pt", map_location="cpu", weights_only=False)["model"])
    model.to(device).eval()

    t0 = time.time()
    part = rdir / "per_class_partial.csv"
    done = set(pd.read_csv(part).mask_id) if part.exists() else set()
    masks = all_masks()
    y_ref, all_bad = None, {}
    for k, (mask_id, ids) in enumerate(masks, 1):
        if mask_id in done:
            continue
        ds = CleanMaskedDataset(base, ids)
        loader = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=0,
                            collate_fn=collate_variable_leads, pin_memory=(device.type == "cuda"))
        y, p = predict(model, loader, device)
        all_bad[mask_id] = ds.n_all_bad
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y, y_ref):
            raise RuntimeError("Row order changed between masks.")
        rows, n = [], len(y)
        for c in range(n_cls):
            pos = int(y[:, c].sum())
            r = dict(method="erm_clean", fold=fold, seed=seed, mask_id=mask_id,
                     lead_names=",".join(STANDARD_LEADS[j] for j in ids), lead_count=len(ids), class_index=c,
                     class_code=inv[c], n_records=n, positives=pos, prevalence=pos / n, auprc=np.nan, auroc=np.nan,
                     records_all_leads_invalid=ds.n_all_bad)
            if 0 < pos < n:
                r["auprc"] = float(average_precision_score(y[:, c], p[:, c]))
                r["auroc"] = float(roc_auc_score(y[:, c], p[:, c]))
            rows.append(r)
        pd.DataFrame(rows).to_csv(safe(part), mode="a", header=not part.exists(), index=False)
        if mask_id == "full_12":
            np.savez_compressed(safe(rdir / "test_full12_probs.npz"), p=p.astype(np.float16), y=y)
        print(f"   clean {fold} {seed}: {k:3d}/256 {mask_id} ({(time.time() - t0) / 60:5.1f} min)", flush=True)

    df = pd.read_csv(part)
    if df.mask_id.nunique() != 256:
        raise RuntimeError(f"Expected 256 lead sets (255 + full_12), found {df.mask_id.nunique()}")
    df.to_csv(safe(rdir / "per_class.csv"), index=False)
    json.dump(dict(fold=fold, seed=seed, clip=CLIP, n_test=int(len(base)), n_masks=256,
                   minutes_eval=round((time.time() - t0) / 60, 1)), open(safe(rdir / "done.json"), "w"), indent=2)
    print(f"[done] clean retrain {fold} {seed}")


def summarize() -> None:
    files = sorted(OUT.glob("erm/holdout_*/seed_*/per_class.csv"))
    if files:
        pd.concat(map(pd.read_csv, files)).to_csv(safe(OUT / "clean255_per_class.csv"), index=False)
    aud = []
    for f in sorted(OUT.glob("erm/holdout_*/seed_*/audit.json")):
        a = json.load(open(f))
        aud.append(dict(fold=f.parts[-3].replace("holdout_", ""), seed=int(f.parts[-2].replace("seed_", "")),
                        best_epoch=a["best_epoch"], best_val_macro_auprc=a["best_val_macro_auprc"],
                        epochs_val_below_0p10=a["epochs_val_below_0p10"], bn_running_var_max=a["bn_running_var_max"],
                        functional=a["functional"],
                        val_by_epoch=json.dumps(a["val_by_epoch"]),
                        train_by_epoch=json.dumps(a["train_macro_auprc_by_epoch"]),
                        **{f"{s}_{k}": v for s, d in a["inputs"].items() for k, v in d.items()}))
    if aud:
        pd.DataFrame(aud).to_csv(safe(OUT / "clean_audit.csv"), index=False)
    print(f"Summary: {len(files)} evaluated runs, {len(aud)} audited -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["cpsc2018", "ptbxl"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="Testing only. Leave unset for the real run (10).")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); return
    install_fix()
    for seed in args.seeds:
        for fold in args.folds:
            print(f"=== clean retrain: ERM {fold} seed {seed} ===")
            rdir = train_one(fold, seed, args)
            evaluate_one(fold, seed, rdir, args)
    summarize()


if __name__ == "__main__":
    main()
