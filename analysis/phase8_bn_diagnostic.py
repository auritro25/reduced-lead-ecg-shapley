r"""Phase 8 read-only diagnostic: extreme normalized values and BatchNorm recalibration.

Install in: E:\reliable_anylead_ecg\scripts\phase8_bn_diagnostic.py
Run from:   E:\reliable_anylead_ecg

  python scripts\phase8_bn_diagnostic.py scan
  python scripts\phase8_bn_diagnostic.py recal

SAFETY
- Never trains weights, never calls an optimizer, never touches the held-out TEST split.
- Never writes inside outputs\core72; checkpoints are opened read-only.
- Results go to outputs\phase8_bn_diagnostic\ only.

PART 1 (scan): reads the float32 signal cache and reports, per source, how many
leads contain normalized values with |x| above 1e2, 1e3 and 1e5. robust_normalize()
divides by 1.4826*MAD + 1e-6, so a lead that is flat for most of the recording
produces values of order 1e5-1e6.

PART 2 (recal): for selected checkpoints, (a) re-scores full-12 validation macro-AUPRC
as saved, then (b) re-estimates BatchNorm running statistics from training batches
(weights unchanged) with inputs clipped to +/-CLIP, and re-scores validation with the
same clipping, then (c) the same without clipping.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "phase8_bn_diagnostic"
PROTECTED = (ROOT / "outputs" / "core72").resolve()

DEFAULT_RUNS = [
    # selected checkpoints that never left the ~0.07 validation floor
    "erm:chapman_shaoxing:42",
    "erm:ptbxl:2026",
    "erm:ningbo:123",
    "erm:cpsc_extra:123",
    # working controls
    "erm:georgia:42",
    "erm:cpsc2018:42",
]


def safe_out(path: Path) -> Path:
    path = path.resolve()
    if path == PROTECTED or PROTECTED in path.parents:
        raise ValueError("Refusing to write inside outputs/core72")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- scan
def scan(args: argparse.Namespace) -> None:
    import yaml

    cfg = yaml.safe_load(open(ROOT / "configs" / "core72" / "erm__holdout_georgia__seed_42.yaml"))
    cache = Path(args.cache_dir or cfg["data"]["cache_dir"])
    meta = json.load(open(cache / "metadata.json", encoding="utf-8"))
    shape = tuple(int(x) for x in meta["shape"])
    sig = np.memmap(cache / "signals_float32.dat", dtype=np.dtype(meta["dtype"]), mode="r", shape=shape)
    index = pd.read_csv(cache / "index.csv", dtype={"record_id": str})
    man = pd.read_csv(ROOT / "data" / "lodo" / "holdout_georgia.csv", dtype=str, usecols=["record_id", "domain_id"])
    dom = dict(zip(man.record_id, man.domain_id))
    leads = list(meta["standard_leads"])

    maxabs = np.zeros((shape[0], shape[1]), dtype=np.float64)
    flat = np.zeros((shape[0], shape[1]), dtype=bool)
    step = 2048
    t0 = time.time()
    for a in range(0, shape[0], step):
        x = np.asarray(sig[a:a + step], dtype=np.float32)
        maxabs[a:a + step] = np.abs(x).max(axis=-1)
        flat[a:a + step] = (x.std(axis=-1) == 0)
        print(f"  scanned {min(a + step, shape[0]):,}/{shape[0]:,}", end="\r", flush=True)
    print(f"\n  done in {time.time() - t0:.0f}s")

    rows = index[["record_id", "cache_row"]].copy()
    rows["domain_id"] = rows.record_id.map(dom).fillna("not_in_six_source_lodo")
    per_lead = pd.DataFrame(maxabs[rows.cache_row.astype(int).values], columns=leads)
    long = pd.concat([rows.reset_index(drop=True), per_lead], axis=1).melt(
        id_vars=["record_id", "cache_row", "domain_id"], var_name="lead", value_name="max_abs")

    summary = []
    for d, g in long.groupby("domain_id"):
        summary.append({
            "domain_id": d,
            "records": g.record_id.nunique(),
            "leads_total": len(g),
            "leads_gt_1e2": int((g.max_abs > 1e2).sum()),
            "leads_gt_1e3": int((g.max_abs > 1e3).sum()),
            "leads_gt_1e5": int((g.max_abs > 1e5).sum()),
            "records_with_any_lead_gt_1e3": int(g[g.max_abs > 1e3].record_id.nunique()),
            "max_abs_overall": float(g.max_abs.max()),
            "p99_max_abs": float(g.max_abs.quantile(0.99)),
        })
    s = pd.DataFrame(summary)
    s.to_csv(safe_out(OUT / "scan_summary_by_source.csv"), index=False)
    long[long.max_abs > 1e2].sort_values("max_abs", ascending=False).to_csv(
        safe_out(OUT / "scan_extreme_leads.csv"), index=False)
    json.dump({
        "cache_dir": str(cache), "shape": shape,
        "exactly_flat_leads": int(flat.sum()),
        "leads_gt_1e3": int((maxabs > 1e3).sum()),
        "leads_gt_1e5": int((maxabs > 1e5).sum()),
        "global_max_abs": float(maxabs.max()),
    }, open(safe_out(OUT / "scan_overall.json"), "w"), indent=2)
    print(s.to_string(index=False))
    print("PASS: scan written to", OUT)


# -------------------------------------------------------------------------- recal
@torch.no_grad()
def val_auprc(model, loader, device, clip):
    from src.evaluation.metrics import multilabel_metrics

    model.eval()
    ys, ps = [], []
    for batch in loader:
        x = batch["signals"].to(device)
        if clip:
            x = x.clamp(-clip, clip)
        logits, _ = model(x, batch["lead_ids"].to(device), batch["lead_mask"].to(device))
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(batch["targets"].cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return float(multilabel_metrics(y, p)["macro_auprc"]), float(np.median(p.std(axis=0)))


@torch.no_grad()
def recalibrate(model, loader, device, clip, n_batches):
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all recalibration batches
    model.eval()
    for m in bns:
        m.train()          # only BatchNorm layers update statistics; dropout stays off
    seen = 0
    for batch in loader:
        x = batch["signals"].to(device)
        if clip:
            x = x.clamp(-clip, clip)
        model(x, batch["lead_ids"].to(device), batch["lead_mask"].to(device))
        seen += 1
        if seen >= n_batches:
            break
    model.eval()
    return seen


def bn_summary(model):
    v = torch.cat([m.running_var.flatten() for m in model.modules()
                   if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)])
    return float(v.max()), float(v.median())


def recal(args: argparse.Namespace) -> None:
    from src.utils.config import load_config
    from src.utils.factory import build_loaders, build_model, resolve_device
    from src.utils.seed import seed_everything

    runs = args.runs or DEFAULT_RUNS
    results = []
    for spec in runs:
        method, fold, seed = spec.split(":")
        cfg_path = ROOT / "configs" / "core72" / f"{method}__holdout_{fold}__seed_{seed}.yaml"
        cfg = load_config(str(cfg_path))
        if args.cache_dir:
            cfg["data"]["cache_dir"] = args.cache_dir
        seed_everything(int(seed))
        device = resolve_device(cfg.get("device", "auto"))
        train_loader, val_loader, _test_loader_unused, n_cls, _ = build_loaders(cfg)
        ckpt = ROOT / cfg["output_dir"] / "best.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        base = build_model(cfg, n_cls)
        base.load_state_dict(state["model"])
        base.to(device)

        row = {"run": spec, "best_epoch": int(state["epoch"]),
               "recorded_val_macro_auprc": float(state["best_metric"])}
        row["saved_bn_var_max"], row["saved_bn_var_median"] = bn_summary(base)
        row["saved_val_macro_auprc"], row["saved_prob_sd"] = val_auprc(base, val_loader, device, 0)
        print(f"\n[{spec}] saved: val={row['saved_val_macro_auprc']:.4f} "
              f"(recorded {row['recorded_val_macro_auprc']:.4f}), BN var max={row['saved_bn_var_max']:.3g}")

        for label, clip in (("clip", args.clip), ("noclip", 0)):
            m = copy.deepcopy(base)
            n = recalibrate(m, train_loader, device, clip, args.batches)
            vmax, vmed = bn_summary(m)
            auprc, sd = val_auprc(m, val_loader, device, clip)
            row.update({f"{label}_batches": n, f"{label}_bn_var_max": vmax,
                        f"{label}_val_macro_auprc": auprc, f"{label}_prob_sd": sd})
            print(f"   recal[{label:6}] val={auprc:.4f}  BN var max={vmax:.3g}  prob sd={sd:.4f}")
            del m
        results.append(row)
        pd.DataFrame(results).to_csv(safe_out(OUT / "recal_results.csv"), index=False)

    json.dump({"clip": args.clip, "batches": args.batches, "results": results,
               "scope": "validation only; weights unchanged; test split never evaluated"},
              open(safe_out(OUT / "recal_results.json"), "w"), indent=2)
    print("\nPASS: results written to", OUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["scan", "recal"])
    ap.add_argument("--cache-dir", default=None, help="Override cache_dir from the configs.")
    ap.add_argument("--runs", nargs="*", help="method:fold:seed, e.g. erm:ptbxl:2026")
    ap.add_argument("--clip", type=float, default=20.0, help="Input clip for the clipped variant.")
    ap.add_argument("--batches", type=int, default=400, help="Training batches used for recalibration.")
    args = ap.parse_args()
    scan(args) if args.part == "scan" else recal(args)


if __name__ == "__main__":
    main()
