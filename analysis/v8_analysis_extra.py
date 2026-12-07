"""Adds the few numbers used by the V8 text that v8_analysis.py does not compute.

Run after v8_analysis.py. Reads the LODO manifests and the 72-run validation histories,
and updates /home/claude/v8/results/key_numbers.json in place.
"""
import json
from collections import Counter

import numpy as np
import pandas as pd

import os
RES = os.environ.get("V8_OUT", "/home/claude/v8/results")
LODO = "/home/claude/up/core72_code_audit/lodo"
FOLDS = ["chapman_shaoxing", "cpsc2018", "cpsc_extra", "georgia", "ningbo", "ptbxl"]

K = json.load(open(f"{RES}/key_numbers.json"))

# Prevalence floor of validation macro-AUPRC: mean class prevalence (classes with >= 1 positive)
floor = []
for f in FOLDS:
    df = pd.read_csv(f"{LODO}/holdout_{f}.csv")
    v = df[df.split == "val"]
    c = Counter(x for l in v["labels_scored26"].fillna("").astype(str).str.split("|") for x in l if x and x != "nan")
    floor.append(np.mean([c[k] / len(v) for k in c]))
K["val_prev_floor_lo"], K["val_prev_floor_hi"] = float(min(floor)), float(max(floor))

# Shape of the above-floor epochs in the 72 validation histories
H = pd.read_csv(f"{RES}/S_val_histories72.csv").sort_values(["method", "fold", "seed", "epoch"])
longest = []
for _, g in H.groupby(["method", "fold", "seed"]):
    hi = (g.val_macro_auprc.values >= 0.10)
    best = cur = 0
    for h in hi:
        cur = cur + 1 if h else 0
        best = max(best, cur)
    longest.append(best)
longest = np.array(longest)
K["epochs_ge_0p10"] = int((H.val_macro_auprc >= 0.10).sum())
K["spike_longest_run"] = int(longest.max())
K["runs_with_spike"] = int((longest > 0).sum())
K["runs_spike_single_only"] = int((longest == 1).sum())
K["spike_max"] = float(H.val_macro_auprc.max())

# NSR prevalence range among sources included in the lead analyses (>= 50 positives)
T1 = pd.read_csv(f"{RES}/T1_splits_support.csv")
inc = T1[T1.NSR_pos >= 50]
K["nsr_prev_inc_lo"], K["nsr_prev_inc_hi"] = float(inc.NSR_prev.min()), float(inc.NSR_prev.max())
K["nsr_prev_inc_lo_src"] = inc.loc[inc.NSR_prev.idxmin(), "fold"]
K["nsr_prev_inc_hi_src"] = inc.loc[inc.NSR_prev.idxmax(), "fold"]

# Full-12 test AUROC/AUPRC (mean over the five diagnoses) for all 72 checkpoints.
# (Same fix as in v8_analysis.py: the original results file names objectives by directory, e.g. "domain_dro".)
import glob
CK = pd.read_csv(f"{RES}/S_checkpoints72.csv")
MM = {"erm": "erm", "domain_dro": "domain", "lead_dro": "lead", "joint_dro": "joint"}
old = pd.read_csv("/home/claude/out/phase5_diagnostics/per_class_run.csv")
o12 = old[old.mask_id == "full_12"].assign(method=lambda d: d.method.map(MM))
agg = o12.groupby(["method", "fold", "seed"]).agg(test5_auroc_full12=("auroc", "mean"), test5_auprc_full12=("auprc", "mean"), n=("auroc", "size")).reset_index()
assert (agg.n == 5).all() and len(agg) == 72
CK = CK.drop(columns=["test5_auroc_full12", "test5_auprc_full12"]).merge(agg.drop(columns="n"), on=["method", "fold", "seed"])
assert len(CK) == 72 and CK.test5_auroc_full12.notna().all()
CK.to_csv(f"{RES}/S_checkpoints72.csv", index=False)
bk, wk = CK[CK.broken.astype(str) == "True"], CK[CK.broken.astype(str) == "False"]
K["broken_auroc_lo"], K["broken_auroc_hi"] = float(bk.test5_auroc_full12.min()), float(bk.test5_auroc_full12.max())
K["working_auroc_lo"], K["working_auroc_hi"] = float(wk.test5_auroc_full12.min()), float(wk.test5_auroc_full12.max())

# Training-mode macro-AUPRC (BatchNorm uses batch statistics) in non-functional vs functional runs
tr = []
for p in glob.glob("/home/claude/ck/*/holdout_*/seed_*/history.json"):
    parts = p.split("/")
    h = json.load(open(p)); ep = sorted(h, key=int)
    tr.append(dict(method=MM[parts[-4]], fold=parts[-3].replace("holdout_", ""), seed=int(parts[-2].replace("seed_", "")),
                   train_last=h[ep[-1]]["train_metrics"]["macro_auprc"]))
TR = pd.DataFrame(tr).merge(CK[["method", "fold", "seed", "broken"]], on=["method", "fold", "seed"])
assert len(TR) == 72
b, w = TR[TR.broken.astype(str) == "True"].train_last, TR[TR.broken.astype(str) == "False"].train_last
K["trainmode_broken_median"], K["trainmode_working_median"] = float(b.median()), float(w.median())
K["trainmode_broken_lo"], K["trainmode_broken_hi"] = float(b.min()), float(b.max())
K["trainmode_working_lo"], K["trainmode_working_hi"] = float(w.min()), float(w.max())
TR.to_csv(f"{RES}/S_trainmode_auprc72.csv", index=False)

json.dump(K, open(f"{RES}/key_numbers.json", "w"), indent=1)
for k in ["val_prev_floor_lo", "val_prev_floor_hi", "epochs_ge_0p10", "spike_longest_run", "runs_with_spike",
          "runs_spike_single_only", "spike_max", "nsr_prev_inc_lo", "nsr_prev_inc_hi", "nsr_prev_inc_lo_src", "nsr_prev_inc_hi_src",
          "trainmode_broken_median", "trainmode_working_median", "trainmode_broken_lo", "trainmode_broken_hi",
          "trainmode_working_lo", "trainmode_working_hi", "broken_auroc_lo", "broken_auroc_hi", "working_auroc_lo", "working_auroc_hi"]:
    print(k, K[k])
print(len(K), "keys")
