r"""Phase 12: gradient-based lead attribution and removal-vs-zero-fill, for comparison with exact Shapley values.

Install in: E:\reliable_anylead_ecg\scripts\phase12_gradient_attribution.py
Run from:   E:\reliable_anylead_ecg

  python scripts\phase12_gradient_attribution.py                  # ERM, seed 42, all 6 folds
  python scripts\phase12_gradient_attribution.py --no-occlusion   # gradients only (faster)
  python scripts\phase12_gradient_attribution.py --summarize

Uses the repaired checkpoints from Phase 9 (outputs\core72_bnrecal\...\recal.pt), all 12 leads, input clip +/-200.
No training. Test split only. Resumable per fold.

(1) Gradient attribution of each diagnosis logit, on that diagnosis' positive test recordings
    (up to --max-pos per class, fixed random sample): integrated gradients (zero baseline,
    --steps midpoint steps) and gradient x input. Lead importance = mean over recordings of the
    summed absolute attribution over time; shares are reported over the 12 leads and over the
    8 independent leads (I, II, V1-V6).
(2) Leave-one-lead-out AUPRC for each of the 12 leads, two ways: the lead REMOVED (masked, as the
    model was trained to handle) and the lead ZERO-FILLED (flat signal kept as present, as in
    occlusion-style attribution of fixed-lead models).
Output: outputs\gradattr\ (never writes inside outputs\core72).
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
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from src.data.dataset import ECGItem, collate_variable_leads  # noqa: E402
from src.data.leads import STANDARD_LEADS, lead_count_group  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.factory import build_loaders, build_model, resolve_device  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

OUT = ROOT / "outputs" / "gradattr"
RECAL = ROOT / "outputs" / "core72_bnrecal"
PROTECTED = (ROOT / "outputs" / "core72").resolve()
BASIS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
COMMON5 = {270492004: "IAVB", 284470004: "PAC", 426783006: "NSR", 713427006: "CRBBB", 733534002: "CLBBB"}
FOLDS = ["chapman_shaoxing", "cpsc2018", "cpsc_extra", "georgia", "ningbo", "ptbxl"]


def safe(path: Path) -> Path:
    r = path.resolve()
    if r == PROTECTED or PROTECTED in r.parents:
        raise ValueError("Refusing to write inside outputs/core72")
    r.parent.mkdir(parents=True, exist_ok=True)
    return r


class LeadEdit(torch.utils.data.Dataset):
    """All 12 leads, with one lead removed ('mask') or zero-filled ('zero'); lead=None keeps all 12."""

    def __init__(self, base, lead=None, how=None):
        self.base, self.lead, self.how = base, lead, how

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = self.base[i]
        if not torch.equal(it.lead_ids, torch.arange(12, dtype=torch.long)):
            raise RuntimeError("Base dataset did not return the 12 canonical leads in order.")
        x, ids = it.signals, it.lead_ids
        if self.lead is not None and self.how == "zero":
            x = x.clone(); x[self.lead] = 0.0
        elif self.lead is not None and self.how == "mask":
            keep = torch.tensor([j for j in range(12) if j != self.lead])
            x, ids = x.index_select(0, keep), keep
        return ECGItem(signals=x, lead_ids=ids, targets=it.targets, domain_id=it.domain_id,
                       lead_group_id=lead_count_group(len(ids)), patient_id=it.patient_id)


@torch.inference_mode()
def predict(model, ds, device, clip, bs):
    ys, ps = [], []
    for b in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate_variable_leads):
        logits, _ = model(b["signals"].to(device).clamp(-clip, clip), b["lead_ids"].to(device), b["lead_mask"].to(device))
        ys.append(b["targets"].numpy()); ps.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(ys).astype(np.int8), np.concatenate(ps)


def gradient_attr(model, ds, idx, cls, device, clip, steps, bs):
    """Mean over recordings of sum_t |attribution| per lead, for IG and gradient x input."""
    ig_sum, gx_sum, n = torch.zeros(12), torch.zeros(12), 0
    loader = DataLoader(Subset(ds, idx), batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate_variable_leads)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    for b in loader:
        x = b["signals"].to(device).clamp(-clip, clip)
        ids, m = b["lead_ids"].to(device), b["lead_mask"].to(device)
        grads = torch.zeros_like(x)
        for a in alphas:                                   # integrated gradients, zero baseline
            xa = (a * x).detach().requires_grad_(True)
            logits, _ = model(xa, ids, m)
            g, = torch.autograd.grad(logits[:, cls].sum(), xa)
            grads += g
        ig = (x * grads / steps).abs().sum(dim=2)          # [B, 12]
        x1 = x.detach().requires_grad_(True)               # gradient x input
        logits, _ = model(x1, ids, m)
        g1, = torch.autograd.grad(logits[:, cls].sum(), x1)
        gx = (x * g1).abs().sum(dim=2)
        ig_sum += ig.detach().cpu().sum(0); gx_sum += gx.detach().cpu().sum(0); n += x.shape[0]
    return (ig_sum / n).numpy(), (gx_sum / n).numpy(), n


def run_fold(fold: str, seed: int, args) -> None:
    fdir = OUT / "erm" / f"holdout_{fold}" / f"seed_{seed}"
    if (fdir / "done.json").exists():
        print(f"[skip] {fold} {seed} (done)"); return
    cfg = load_config(str(ROOT / "configs" / "core72" / f"erm__holdout_{fold}__seed_{seed}.yaml"))
    if args.cache_dir:
        cfg["data"]["cache_dir"] = args.cache_dir
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))
    _, _, test_loader, n_cls, _ = build_loaders(cfg)
    base = test_loader.dataset
    label_map = json.load(open(ROOT / cfg["data"]["label_map"], encoding="utf-8"))
    inv = {int(v): int(k) for k, v in label_map.items()}
    cls5 = {i: COMMON5[inv[i]] for i in range(n_cls) if inv[i] in COMMON5}
    state = torch.load(RECAL / "erm" / f"holdout_{fold}" / f"seed_{seed}" / "recal.pt", map_location="cpu", weights_only=False)
    clip = float(state.get("clip", 200.0))
    model = build_model(cfg, n_cls); model.load_state_dict(state["model"]); model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.time()

    # labels once (full 12 leads) to select positives
    y, _ = predict(model, LeadEdit(base), device, clip, args.eval_batch_size)
    rng = np.random.default_rng(seed)
    rows = []
    for c, dx in cls5.items():
        pos = np.flatnonzero(y[:, c])
        if len(pos) == 0:
            continue
        idx = np.sort(rng.choice(pos, size=min(len(pos), args.max_pos), replace=False)).tolist()
        ig, gx, n = gradient_attr(model, LeadEdit(base), idx, c, device, clip, args.steps, args.grad_batch_size)
        for meth, v in (("integrated_gradients", ig), ("gradient_x_input", gx)):
            v8 = np.array([v[STANDARD_LEADS.index(l)] for l in BASIS])
            for j, lead in enumerate(STANDARD_LEADS):
                rows.append(dict(fold=fold, seed=seed, dx=dx, method=meth, lead=lead, attribution=float(v[j]),
                                 share12=float(v[j] / v.sum()),
                                 share8=float(v[j] / v8.sum()) if lead in BASIS else np.nan,
                                 n_records=n, positives_total=int(len(pos))))
        print(f"   {fold}: gradients for {dx} on {n} positives ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.DataFrame(rows).to_csv(safe(fdir / "gradient_attribution.csv"), index=False)

    if not args.no_occlusion:
        occ = []
        y0, p0 = predict(model, LeadEdit(base), device, clip, args.eval_batch_size)
        base_ap = {c: average_precision_score(y0[:, c], p0[:, c]) for c in cls5 if 0 < y0[:, c].sum() < len(y0)}
        for j, lead in enumerate(STANDARD_LEADS):
            for how in ("mask", "zero"):
                yy, pp = predict(model, LeadEdit(base, j, how), device, clip, args.eval_batch_size)
                for c, ap0 in base_ap.items():
                    occ.append(dict(fold=fold, seed=seed, dx=cls5[c], lead=lead, how=how, auprc_full12=float(ap0),
                                    auprc_without=float(average_precision_score(yy[:, c], pp[:, c])),
                                    prevalence=float(yy[:, c].mean())))
            print(f"   {fold}: leave-one-out {lead} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        o = pd.DataFrame(occ); o["drop"] = o.auprc_full12 - o.auprc_without
        o.to_csv(safe(fdir / "leave_one_out.csv"), index=False)
    json.dump(dict(fold=fold, seed=seed, steps=args.steps, max_pos=args.max_pos, clip=clip,
                   minutes=round((time.time() - t0) / 60, 1)), open(safe(fdir / "done.json"), "w"), indent=2)
    print(f"[done] {fold} {seed}")


def summarize() -> None:
    for name in ("gradient_attribution", "leave_one_out"):
        files = sorted(OUT.glob(f"erm/holdout_*/seed_*/{name}.csv"))
        if files:
            pd.concat(map(pd.read_csv, files)).to_csv(safe(OUT / f"{name}_all.csv"), index=False)
    print(f"Summary written -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=FOLDS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--max-pos", type=int, default=500)
    ap.add_argument("--grad-batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-occlusion", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); return
    for seed in args.seeds:
        for fold in args.folds:
            print(f"=== gradient attribution: ERM {fold} seed {seed} ===")
            run_fold(fold, seed, args)
    summarize()


if __name__ == "__main__":
    main()
