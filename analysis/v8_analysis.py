"""V8 consolidated analysis: every number in the manuscript is produced here.

Inputs: user's result files (copied under /home/claude) and uploaded CSVs.
Outputs: /home/claude/v8/results/*.csv and key_numbers.json
"""
import glob, itertools, json, math, os, sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, chi2

OUT = os.environ.get("V8_OUT", "/home/claude/v8/results"); os.makedirs(OUT, exist_ok=True)
K = {}
def put(k, v):
    if isinstance(v, (np.floating,)): v = float(v)
    if isinstance(v, (np.integer,)): v = int(v)
    K[k] = v

FOLDS = ["chapman_shaoxing", "cpsc2018", "cpsc_extra", "georgia", "ningbo", "ptbxl"]
DX = {733534002: "CLBBB", 713427006: "CRBBB", 270492004: "IAVB", 426783006: "NSR", 284470004: "PAC"}
DXORD = ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"]
CIDX = {4: "CLBBB", 5: "CRBBB", 6: "IAVB", 14: "NSR", 15: "PAC"}
EXCL = {("NSR", "cpsc_extra"), ("CLBBB", "cpsc_extra")}
L12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
B8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
MAN = "/home/claude/up/core72_code_audit/lodo"
UP = "/mnt/user-data/uploads"
def ci(x): return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))

# =============================================================== 1. splits and support
rows = []
for f in FOLDS:
    m = pd.read_csv(f"{MAN}/holdout_{f}.csv", dtype=str, usecols=["record_id", "patient_id", "domain_id", "split"])
    c = m.split.value_counts()
    rows.append(dict(fold=f, train=int(c["train"]), val=int(c["val"]), test=int(c["test"])))
    if f == "ptbxl":
        p = m[m.domain_id == "ptbxl"]
        put("ptbxl_records", len(p)); put("ptbxl_patients", p.patient_id.nunique())
split = pd.DataFrame(rows).set_index("fold")
ex = pd.read_csv(os.environ.get("EX_CSV", "/home/claude/ex/ex.csv"))
EX_SEEDS = [int(x) for x in os.environ.get("EX_SEEDS", "42").split(",")]
ex["code"] = ex.lead_names.map(lambda s: sum(1 << b for b, x in enumerate(B8) if x in set(s.split(","))))
sup = ex[(ex.code == 255) & ex.class_code.isin(DX)].assign(dx=lambda d: d.class_code.map(DX))
pos = sup.pivot_table(index="fold", columns="dx", values="positives").astype(int)[DXORD]
prv = sup.pivot_table(index="fold", columns="dx", values="prevalence")[DXORD] * 100
T1 = split.join(pos.add_suffix("_pos")).join(prv.add_suffix("_prev"))
T1.to_csv(f"{OUT}/T1_splits_support.csv")
put("n_records", int(split.test.sum()))
for f in FOLDS:
    for d in DXORD:
        put(f"pos_{f}_{d}", int(pos.loc[f, d])); put(f"prev_{f}_{d}", float(prv.loc[f, d]))

# =============================================================== 2. model size
sys.path.insert(0, "/home/claude/up/core72_code_audit")
from src.models.anylead import AnyLeadECGModel
mdl = AnyLeadECGModel(num_classes=26, embedding_dim=128, encoder_channels=(32, 64, 128),
                      transformer_layers=2, attention_heads=4, dropout=0.1)
n_all = sum(p.numel() for p in mdl.parameters())
n_rel = sum(p.numel() for n_, p in mdl.named_parameters() if n_.startswith("reliability_head"))
put("params_total", n_all); put("params_without_reliability_head", n_all - n_rel)
put("n_bn_layers", sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in mdl.modules()))

# =============================================================== 3. failure: 72 checkpoints
old = pd.read_csv("/home/claude/out/phase5_diagnostics/per_class_run.csv")
old["dx"] = old.class_code.map(DX)
MD = {"erm": "erm", "domain_dro": "domain", "lead_dro": "lead", "joint_dro": "joint"}
ck = []; hist_rows = []
for mdir, mname in MD.items():
    for f in FOLDS:
        for s in (42, 123, 2026):
            d = f"/home/claude/ck/{mdir}/holdout_{f}/seed_{s}"
            st = torch.load(f"{d}/best.pt", map_location="cpu", weights_only=False)
            sd = st["model"]
            v = torch.cat([t.flatten() for k_, t in sd.items() if k_.endswith("running_var")])
            z = np.load(f"{d}/test_predictions.npz", allow_pickle=False)
            P = z[[k_ for k_ in z.files if "prob" in k_][0]]
            h = json.load(open(f"{d}/history.json"))
            vals = [h[e]["val_metrics"]["macro_auprc"] for e in sorted(h, key=int)]
            for e, vv in enumerate(vals, 1):
                hist_rows.append(dict(method=mname, fold=f, seed=s, epoch=e, val_macro_auprc=vv))
            o = old[(old.method == mdir) & (old.fold == f) & (old.seed == s) & (old.mask_id == "full_12")]  # results file uses directory names
            assert len(o) == 5, (mdir, f, s, len(o))
            ck.append(dict(method=mname, fold=f, seed=s, best_epoch=int(st["epoch"]),
                           selected_val=float(st["best_metric"]), bn_var_max=float(v.max()),
                           bn_var_median=float(v.median()), test_prob_sd_median=float(np.median(P.std(0))),
                           test5_auroc_full12=float(o.auroc.mean()), test5_auprc_full12=float(o.auprc.mean()),
                           val_last=vals[-1], val_max=max(vals), val_min=min(vals),
                           frac_epochs_below_0p10=float(np.mean(np.array(vals) < 0.10)), n_epochs=len(vals)))
CK = pd.DataFrame(ck)
CK["broken"] = CK.selected_val < 0.20
CK.to_csv(f"{OUT}/S_checkpoints72.csv", index=False)
pd.DataFrame(hist_rows).to_csv(f"{OUT}/S_val_histories72.csv", index=False)
b, w = CK[CK.broken], CK[~CK.broken]
put("n_ckpt", len(CK)); put("n_broken", int(CK.broken.sum()))
put("broken_per_method", CK.groupby("method").broken.sum().astype(int).to_dict())
put("gap_lo", float(b.selected_val.max())); put("gap_hi", float(w.selected_val.min()))
put("broken_val_lo", float(b.selected_val.min())); put("broken_val_hi", float(b.selected_val.max()))
put("broken_bnvar_min", float(b.bn_var_max.min())); put("broken_bnvar_max", float(b.bn_var_max.max()))
put("working_bnvar_max", float(w.bn_var_max.max())); put("working_bnvar_min", float(w.bn_var_max.min()))
put("n_overlap_bnvar", int(((b.bn_var_max.min() <= w.bn_var_max)).sum()))
put("broken_sd_max", float(b.test_prob_sd_median.max())); put("working_sd_min", float(w.test_prob_sd_median.min()))
put("broken_sd_median", float(b.test_prob_sd_median.median())); put("working_sd_median", float(w.test_prob_sd_median.median()))
put("broken_auroc_lo", float(b.test5_auroc_full12.min())); put("broken_auroc_hi", float(b.test5_auroc_full12.max()))
put("working_auroc_lo", float(w.test5_auroc_full12.min())); put("working_auroc_hi", float(w.test5_auroc_full12.max()))
put("runs_best_minus_last_gt_0p10", int(((CK.selected_val - CK.val_last) > 0.10).sum()))
put("runs_range_gt_0p30", int(((CK.val_max - CK.val_min) > 0.30).sum()))
H = pd.DataFrame(hist_rows)
put("epochs_total", len(H)); put("epochs_below_0p10", int((H.val_macro_auprc < 0.10).sum()))
put("runs_never_above_0p20", int((CK.val_max < 0.20).sum()))
put("erm_broken", int(CK[CK.method == "erm"].broken.sum()))
# rank correlation BN var vs selected val
put("spearman_bnvar_val", float(spearmanr(np.log10(CK.bn_var_max), CK.selected_val)[0]))

# pilot runs (same pipeline, not part of the 72)
pil = []
for dname in ["erm_cpsc_extra_seed42", "erm_cpsc_extra_fast_seed42", "cache_validation_fp32_b16_seed42", "cache_validation_bf16_b16_seed42"]:
    d = f"/home/claude/last/New folder/{dname}"
    st = torch.load(f"{d}/best.pt", map_location="cpu", weights_only=False)
    v = torch.cat([t.flatten() for k_, t in st["model"].items() if k_.endswith("running_var")])
    h = json.load(open(f"{d}/history.json")); vals = [h[e]["val_metrics"]["macro_auprc"] for e in sorted(h, key=int)]
    pil.append(dict(run=dname, epochs=len(vals), val_max=max(vals), bn_var_max=float(v.max())))
pd.DataFrame(pil).to_csv(f"{OUT}/S_pilot_runs.csv", index=False)
put("pilot_bnvar_min", min(p["bn_var_max"] for p in pil)); put("pilot_val_max", max(p["val_max"] for p in pil))

# ---- cache scan
scan = pd.read_csv(f"{UP}/11c93f40-scan_summary_by_source.csv")
scan.to_csv(f"{OUT}/S_scan_by_source.csv", index=False)
so = json.load(open(f"{UP}/737aeb00-scan_overall.json"))
xl = pd.read_csv(f"{UP}/0c063bdf-scan_extreme_leads.csv", dtype={"record_id": str})
big = xl[xl.max_abs > 1e3]; recs = set(big.record_id)
put("scan_leads_gt_1e3", int(so["leads_gt_1e3"])); put("scan_leads_gt_1e5", int(so["leads_gt_1e5"]))
put("scan_flat_leads", int(so["exactly_flat_leads"])); put("scan_global_max", float(so["global_max_abs"]))
put("scan_records_gt_1e3", len(recs)); put("scan_records_pct", 100 * len(recs) / 87663)
put("scan_records_all12", int((big.groupby("record_id").size() == 12).sum()))
put("scan_records_one", int((big.groupby("record_id").size() == 1).sum()))
put("scan_p99_lo", float(scan.p99_max_abs.min())); put("scan_p99_hi", float(scan.p99_max_abs.max()))
put("scan_chapman_max", float(scan.set_index("domain_id").loc["chapman_shaoxing", "max_abs_overall"]))
put("scan_recs_by_source", scan.set_index("domain_id").records_with_any_lead_gt_1e3.astype(int).to_dict())
put("scan_total_leads", int(scan.leads_total.sum()))
put("clip_leads_gt_200", int((xl.max_abs > 200).sum())); put("clip_records_gt_200", int(xl[xl.max_abs > 200].record_id.nunique()))
exp = []
for f in FOLDS:
    m = pd.read_csv(f"{MAN}/holdout_{f}.csv", dtype=str, usecols=["record_id", "split"])
    c = m[m.record_id.isin(recs)].split.value_counts()
    exp.append(dict(fold=f, train=int(c.get("train", 0)), val=int(c.get("val", 0)), test=int(c.get("test", 0)),
                    train_batches_per_epoch=int(math.ceil(split.loc[f, "train"] / 16))))
EXP = pd.DataFrame(exp); EXP.to_csv(f"{OUT}/S_extreme_exposure_by_fold.csv", index=False)
put("exposure_train_lo", int(EXP.train.min())); put("exposure_train_hi", int(EXP.train.max()))
EXP["batches_between"] = EXP.train_batches_per_epoch / EXP.train
put("batches_between_lo", float(EXP.batches_between.min())); put("batches_between_hi", float(EXP.batches_between.max()))

# ---- phase 8 (6 runs) and phase 9 (18 ERM runs)
p8 = pd.read_csv(f"{UP}/7cfff0ec-recal_results.csv"); p8.to_csv(f"{OUT}/S_phase8_recal6.csv", index=False)
put("p8_noclip_val_hi", float(p8.noclip_val_macro_auprc.max())); put("p8_noclip_val_lo", float(p8.noclip_val_macro_auprc.min()))
put("p8_noclip_bnvar_min", float(p8.noclip_bn_var_max.min()))
p9 = pd.read_csv(f"{UP}/c7b1fdee-recal_runs.csv"); p9.to_csv(f"{OUT}/S_phase9_recal18.csv", index=False)
bb = p9.original_val_macro_auprc < 0.20
put("p9_after_lo", float(p9.recal_val_macro_auprc.min())); put("p9_after_hi", float(p9.recal_val_macro_auprc.max()))
put("p9_broken_before_lo", float(p9[bb].original_val_macro_auprc.min())); put("p9_broken_before_hi", float(p9[bb].original_val_macro_auprc.max()))
put("p9_broken_after_lo", float(p9[bb].recal_val_macro_auprc.min())); put("p9_broken_after_hi", float(p9[bb].recal_val_macro_auprc.max()))
put("p9_working_delta_lo", float((p9[~bb].recal_val_macro_auprc - p9[~bb].original_val_macro_auprc).min()))
put("p9_working_delta_hi", float((p9[~bb].recal_val_macro_auprc - p9[~bb].original_val_macro_auprc).max()))
put("p9_recal_bnvar_max", float(p9.recal_bn_var_max.max()))
put("p9_n_broken", int(bb.sum()))

# =============================================================== 4. 27-mask suite (ERM)
rec = pd.read_csv("/home/claude/rc/pc.csv"); rec["dx"] = rec.class_code.map(DX)
def erm_dx(R, dx):
    s = R[(R.method == "erm") & (R.dx == dx)].copy()
    s = s[~s.fold.isin([f for d_, f in EXCL if d_ == dx])]
    full = s[s.mask_id == "full_12"].set_index(["fold", "seed"]).auprc
    s = s[s.mask_id != "full_12"].copy()
    s["ret"] = s.auprc.values / full.loc[list(zip(s.fold, s.seed))].values
    return s
def reproducibility(R, dx):
    s = erm_dx(R, dx)
    a = s.groupby(["fold", "mask_id", "lead_count"], as_index=False).auprc.mean()
    a["c"] = a.auprc - a.groupby(["fold", "lead_count"]).auprc.transform("mean")
    P = a.pivot(index="mask_id", columns="fold", values="auprc"); C = a.pivot(index="mask_id", columns="fold", values="c")
    fp = list(itertools.combinations(P.columns, 2))
    raw = np.median([spearmanr(P[x], P[y])[0] for x, y in fp]); adj = np.median([spearmanr(C[x], C[y])[0] for x, y in fp])
    s["c"] = s.auprc - s.groupby(["fold", "seed", "lead_count"]).auprc.transform("mean")
    Q = s.pivot_table(index="mask_id", columns=["fold", "seed"], values="c")
    wi = [spearmanr(Q[(f, x)], Q[(f, y)])[0] for f in P.columns for x, y in itertools.combinations((42, 123, 2026), 2)]
    cr = [spearmanr(Q[(x, k)], Q[(y, k)])[0] for k in (42, 123, 2026) for x, y in fp]
    return dict(dx=dx, n_sources=len(P.columns), raw_src=raw, adj_src=adj, within_seed=np.median(wi),
                within_q1=np.percentile(wi, 25), within_q3=np.percentile(wi, 75), cross_seed=np.median(cr),
                cross_q1=np.percentile(cr, 25), cross_q3=np.percentile(cr, 75), n_within=len(wi), n_cross=len(cr))
def decomposition(R, dx):
    s = erm_dx(R, dx)
    y = s.pivot_table(index=["fold", "seed"], columns="mask_id", values="ret")
    masks = list(y.columns); cnt = s.drop_duplicates("mask_id").set_index("mask_id").lead_count.loc[masks].values
    folds = sorted(s.fold.unique()); Y = np.stack([y.loc[f].values for f in folds])
    g = Y.mean(); T = ((Y - g) ** 2).sum(); nS, nK, nM = Y.shape
    src = Y.mean((1, 2)); m = Y.mean((0, 1)); sm = Y.mean(1); sk = Y.mean(2)
    cmv = np.array([m[cnt == c].mean() for c in cnt])
    smi = sm - src[:, None] - m[None, :] + g
    scm = np.stack([[smi[i][cnt == c].mean() for c in cnt] for i in range(nS)])
    res = Y - sm[:, None, :] - sk[:, :, None] + src[:, None, None]
    ss = {"source": nK * nM * ((src - g) ** 2).sum(), "count": nS * nK * ((cmv - g) ** 2).sum(),
          "identity_within_count": nS * nK * ((m - cmv) ** 2).sum(), "source_x_count": nK * (scm ** 2).sum(),
          "source_x_identity": nK * ((smi - scm) ** 2).sum(), "seed_offset": nM * ((sk - src[:, None]) ** 2).sum(),
          "seed_x_mask": (res ** 2).sum()}
    out = {k_: 100 * v_ / T for k_, v_ in ss.items()}; out["sum_check"] = sum(ss.values()) / T; out["dx"] = dx
    return out
R4 = []
for tag, R in (("original", old), ("recalibrated", rec)):
    for dx in DXORD:
        r = reproducibility(R, dx); d = decomposition(R, dx)
        R4.append(dict(version=tag, **r, **{k_: v_ for k_, v_ in d.items() if k_ != "dx"}))
R4 = pd.DataFrame(R4); R4.to_csv(f"{OUT}/T3_reproducibility_decomposition.csv", index=False)
for _, r in R4.iterrows():
    for col in ["raw_src", "adj_src", "within_seed", "cross_seed", "count", "identity_within_count",
                "source_x_identity", "seed_x_mask", "source", "source_x_count", "seed_offset"]:
        put(f"r27_{r.version}_{r.dx}_{col}", float(r[col]))
# full-12 performance (recalibrated, 3 seeds)
f12 = rec[(rec.method == "erm") & (rec.mask_id == "full_12") & rec.dx.notna()]
T2 = f12.groupby(["fold", "dx"]).agg(auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std"),
                                      auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std")).reset_index()
T2.to_csv(f"{OUT}/T2_full12_performance.csv", index=False)
f12o = old[(old.method == "erm") & (old.mask_id == "full_12") & old.dx.notna()]
T2o = f12o.groupby(["fold", "dx"]).agg(auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std")).reset_index()
T2o.to_csv(f"{OUT}/S_full12_performance_original.csv", index=False)
put("seedsd_recal_median", float(T2.auprc_sd.median())); put("seedsd_orig_median", float(T2o.auprc_sd.median()))
put("seedsd_recal_max", float(T2.auprc_sd.max())); put("seedsd_orig_max", float(T2o.auprc_sd.max()))
# mean full-12 AUPRC per dx across sources (excl. low-support)
for dx in DXORD:
    t = T2[(T2.dx == dx) & ~T2.fold.isin([f for d_, f in EXCL if d_ == dx])]
    put(f"full12_auprc_mean_{dx}", float(t.auprc_mean.mean())); put(f"full12_auroc_mean_{dx}", float(t.auroc_mean.mean()))
    put(f"full12_auprc_lo_{dx}", float(t.auprc_mean.min())); put(f"full12_auprc_hi_{dx}", float(t.auprc_mean.max()))
    put(f"full12_auroc_lo_{dx}", float(t.auroc_mean.min())); put(f"full12_auroc_hi_{dx}", float(t.auroc_mean.max()))
# ideal rank of each of the 27 masks
Bm = np.zeros((12, 8)); Bm[0, 0] = 1; Bm[1, 1] = 1; Bm[2, :2] = [-1, 1]; Bm[3, :2] = [-.5, -.5]; Bm[4, :2] = [1, -.5]; Bm[5, :2] = [-.5, 1]
for i in range(6): Bm[6 + i, 2 + i] = 1
inv = rec.drop_duplicates("mask_id")[["mask_id", "lead_names", "lead_count"]].copy()
inv["ideal_rank"] = inv.lead_names.map(lambda s: int(np.linalg.matrix_rank(Bm[[L12.index(x) for x in s.split(",")]])))
inv.sort_values(["lead_count", "mask_id"]).to_csv(f"{OUT}/S_mask_inventory27.csv", index=False)

# =============================================================== 5. exhaustive 255 (ERM, seed 42)
n = 8
wS = {k_: math.factorial(k_) * math.factorial(n - k_ - 1) / math.factorial(n) for k_ in range(n)}
pc = np.array([bin(c).count("1") for c in range(256)])
M = np.zeros((8, 256))
for i in range(8):
    for S in range(256):
        if S >> i & 1: continue
        M[i, S | 1 << i] += wS[pc[S]]; M[i, S] -= wS[pc[S]]
# pairwise Shapley interaction weights
wI = {k_: math.factorial(k_) * math.factorial(n - k_ - 2) / math.factorial(n - 1) for k_ in range(n - 1)}
MI = {}
for i, j in itertools.combinations(range(8), 2):
    row = np.zeros(256)
    for S in range(256):
        if S >> i & 1 or S >> j & 1: continue
        ww = wI[pc[S]]; row[S | 1 << i | 1 << j] += ww; row[S | 1 << i] -= ww; row[S | 1 << j] -= ww; row[S] += ww
    MI[(i, j)] = row
X1 = np.array([[c >> b_ & 1 for b_ in range(8)] for c in range(1, 256)], float)
A_add = np.c_[np.ones(255), X1]; A_cnt = pd.get_dummies(pc[1:]).values.astype(float)
A_cl = np.c_[A_cnt, X1]
A_pair = np.c_[A_add, np.array([X1[:, a] * X1[:, b_] for a, b_ in itertools.combinations(range(8), 2)]).T]
def r2(Y, A):
    Y = np.atleast_2d(Y); beta = np.linalg.lstsq(A, Y.T, rcond=None)[0]; res = Y.T - A @ beta
    tss = ((Y.T - Y.T.mean(0)) ** 2).sum(0); return 1 - (res ** 2).sum(0) / tss
def kendall_w(P):  # P: m sources x 8 leads
    Rk = np.argsort(np.argsort(P, 1), 1) + 1.0; m_, k_ = Rk.shape
    return 12 * np.sum((Rk.sum(0) - m_ * (k_ + 1) / 2) ** 2) / (m_ ** 2 * (k_ ** 3 - k_))
# fp32 values
V32 = {}; V32roc = {}
for cc, dx in DX.items():
    for f in FOLDS:
        if (dx, f) in EXCL: continue
        g = ex[(ex.class_code == cc) & (ex.fold == f)]
        v = np.full(256, np.nan); v[g.code.values] = g.auprc.values; v[0] = g.prevalence.iloc[0]; V32[(dx, f)] = v
        u = np.full(256, np.nan); u[g.code.values] = g.auroc.values; u[0] = 0.5; V32roc[(dx, f)] = u
# bootstrap values (float16 probabilities, 1000 patient-level resamples; row 0 = original sample)
VB = {}; npat = {}
for f in FOLDS:
    z = np.load(os.environ.get("BOOT_PATTERN", "/home/claude/ex/boot_{f}.npz").format(f=f))
    npat[f] = int(z["npat"])
    for j, c in enumerate(z["class_index"]):
        dx = CIDX[int(c)]
        if (dx, f) in EXCL: continue
        VB[(dx, f)] = z["V"][j]
put("boot_B", int(VB[("CRBBB", "ptbxl")].shape[0] - 1)); put("boot_npat", npat)
put("boot_f16_max_abs_diff", float(max(np.nanmax(np.abs(VB[k_][0, 1:] - V32[k_][1:])) for k_ in V32)))
eff = max(abs((V32[k_] @ M.T).sum() - (V32[k_][255] - V32[k_][0])) for k_ in V32); put("shapley_efficiency_err", float(eff))

shap_rows = []; pooled_rows = []; r2_rows = []; inter_rows = []; single_rows = []
for dx in DXORD:
    srcs = [f for f in FOLDS if (dx, f) in V32]
    Phi = {f: V32[(dx, f)] @ M.T for f in srcs}
    PhiB = {f: VB[(dx, f)][1:] @ M.T for f in srcs}
    Bn = min(x.shape[0] for x in PhiB.values())
    pooled = np.mean([Phi[f] for f in srcs], 0); pooledB = np.mean([PhiB[f][:Bn] for f in srcs], 0)
    order = np.argsort(-pooled); t1_, t2_ = order[0], order[1]
    for i in range(8):
        lo, hi = ci(pooledB[:, i])
        pooled_rows.append(dict(dx=dx, lead=B8[i], shapley=pooled[i], ci_lo=lo, ci_hi=hi, rank=int(np.where(order == i)[0][0]) + 1,
                                share=pooled[i] / pooled.sum()))
        for f in srcs:
            lo, hi = ci(PhiB[f][:, i])
            shap_rows.append(dict(dx=dx, fold=f, lead=B8[i], shapley=Phi[f][i], ci_lo=lo, ci_hi=hi,
                                  share=Phi[f][i] / Phi[f].sum()))
    d12 = pooled[t1_] - pooled[t2_]; d12B = pooledB[:, t1_] - pooledB[:, t2_]
    rest = [i for i in range(8) if i != t1_]
    dm = pooled[t1_] - pooled[rest].mean(); dmB = pooledB[:, t1_] - pooledB[:, rest].mean(1)
    per_src_sig = sum(ci(PhiB[f][:, t1_] - PhiB[f][:, rest].mean(1))[0] > 0 for f in srcs)
    top_each = {f: B8[int(np.argmax(Phi[f]))] for f in srcs}
    Wp = kendall_w(np.stack([Phi[f] for f in srcs])); WB = np.array([kendall_w(np.stack([PhiB[f][b_] for f in srcs])) for b_ in range(Bn)])
    m_ = len(srcs); pW = float(chi2.sf(m_ * 7 * Wp, 7))
    loso = {f: B8[int(np.argmax(np.mean([Phi[g_] for g_ in srcs if g_ != f], 0)))] for f in srcs}
    put(f"ex_{dx}_order", [B8[i] for i in order]); put(f"ex_{dx}_top", B8[t1_]); put(f"ex_{dx}_second", B8[t2_])
    put(f"ex_{dx}_top_val", float(pooled[t1_])); put(f"ex_{dx}_top_ci", ci(pooledB[:, t1_]))
    put(f"ex_{dx}_second_val", float(pooled[t2_]))
    put(f"ex_{dx}_d12", float(d12)); put(f"ex_{dx}_d12_ci", ci(d12B))
    put(f"ex_{dx}_dmean", float(dm)); put(f"ex_{dx}_dmean_ci", ci(dmB))
    put(f"ex_{dx}_n_src", m_); put(f"ex_{dx}_src_sig", int(per_src_sig))
    put(f"ex_{dx}_top_each", top_each); put(f"ex_{dx}_n_top_match", int(sum(v_ == B8[t1_] for v_ in top_each.values())))
    put(f"ex_{dx}_W", float(Wp)); put(f"ex_{dx}_W_ci", ci(WB)); put(f"ex_{dx}_W_p", pW)
    put(f"ex_{dx}_loso", loso); put(f"ex_{dx}_loso_stable", int(sum(v_ == B8[t1_] for v_ in loso.values())))
    put(f"ex_{dx}_lowest", B8[order[-1]]); put(f"ex_{dx}_lowest_val", float(pooled[order[-1]]))
    put(f"ex_{dx}_gain_mean", float(np.mean([V32[(dx, f)][255] - V32[(dx, f)][0] for f in srcs])))
    # R2: count-only vs which-leads
    rc = {f: float(r2(V32[(dx, f)][1:], A_cnt)[0]) for f in srcs}; ra = {f: float(r2(V32[(dx, f)][1:], A_add)[0]) for f in srcs}
    rcl = {f: float(r2(V32[(dx, f)][1:], A_cl)[0]) for f in srcs}; rp = {f: float(r2(V32[(dx, f)][1:], A_pair)[0]) for f in srcs}
    dB = np.stack([r2(VB[(dx, f)][1:Bn + 1, 1:], A_add) - r2(VB[(dx, f)][1:Bn + 1, 1:], A_cnt) for f in srcs])
    per_src_r2sig = int(sum(ci(dB[i])[0] > 0 for i in range(len(srcs))))
    dmed = float(np.median([ra[f] - rc[f] for f in srcs])); dmedB = np.median(dB, 0)
    for f in srcs:
        r2_rows.append(dict(dx=dx, fold=f, r2_count=rc[f], r2_leads=ra[f], r2_count_plus_leads=rcl[f], r2_pairwise=rp[f]))
    put(f"r2_{dx}_count", float(np.median(list(rc.values())))); put(f"r2_{dx}_leads", float(np.median(list(ra.values()))))
    put(f"r2_{dx}_cl", float(np.median(list(rcl.values())))); put(f"r2_{dx}_pair", float(np.median(list(rp.values()))))
    put(f"r2_{dx}_diff", dmed); put(f"r2_{dx}_diff_ci", ci(dmedB)); put(f"r2_{dx}_src_sig", per_src_r2sig)
    put(f"r2_{dx}_src_pos", int(sum(ra[f] > rc[f] for f in srcs)))
    # single-lead and interactions
    for i in range(8):
        single_rows.append(dict(dx=dx, lead=B8[i], auprc_single=float(np.mean([V32[(dx, f)][1 << i] for f in srcs]))))
    for (i, j), row in MI.items():
        val = np.mean([V32[(dx, f)] @ row for f in srcs])
        valB = np.mean([VB[(dx, f)][1:Bn + 1] @ row for f in srcs], 0)
        lo, hi = ci(valB)
        inter_rows.append(dict(dx=dx, pair=f"{B8[i]}-{B8[j]}", interaction=float(val), ci_lo=lo, ci_hi=hi))
    # AUROC sensitivity
    PhiR = np.mean([V32roc[(dx, f)] @ M.T for f in srcs], 0)
    rho = spearmanr(pooled, PhiR)[0]
    put(f"auroc_{dx}_rho", float(rho)); put(f"auroc_{dx}_top3", [B8[i] for i in np.argsort(-PhiR)[:3]])
    put(f"auprc_{dx}_top3", [B8[i] for i in order[:3]])
    # identity vs count descriptive: best 2-lead subset vs 4-lead subsets
    frac = []
    for f in srcs:
        v = V32[(dx, f)]; two = [c for c in range(256) if pc[c] == 2]; four = [c for c in range(256) if pc[c] == 4]
        frac.append(np.mean(v[four] < max(v[two])))
    put(f"best2_beats_frac4_{dx}", float(np.median(frac)))
    # within-count spread vs between-count step
    spread = []; step = []
    for f in srcs:
        v = V32[(dx, f)]
        spread.append(np.median([v[pc == k_].max() - v[pc == k_].min() for k_ in range(2, 8)]))
        means = [v[pc == k_].mean() for k_ in range(1, 9)]; step.append(np.median(np.diff(means)[1:7]))
    put(f"spread_within_{dx}", float(np.median(spread))); put(f"step_between_{dx}", float(np.median(step)))
pd.DataFrame(shap_rows).to_csv(f"{OUT}/S_shapley_by_source.csv", index=False)
PO = pd.DataFrame(pooled_rows); PO.to_csv(f"{OUT}/T4_shapley_pooled.csv", index=False)
pd.DataFrame(r2_rows).to_csv(f"{OUT}/S_r2_by_source.csv", index=False)
IN = pd.DataFrame(inter_rows); IN.to_csv(f"{OUT}/S_shapley_interactions.csv", index=False)
pd.DataFrame(single_rows).to_csv(f"{OUT}/S_single_lead_auprc.csv", index=False)
for dx in DXORD:
    g = IN[IN.dx == dx].sort_values("interaction")
    put(f"int_{dx}_most_neg", [g.iloc[0].pair, float(g.iloc[0].interaction), float(g.iloc[0].ci_lo), float(g.iloc[0].ci_hi)])
    put(f"int_{dx}_most_pos", [g.iloc[-1].pair, float(g.iloc[-1].interaction), float(g.iloc[-1].ci_lo), float(g.iloc[-1].ci_hi)])
    put(f"int_{dx}_n_neg_sig", int((g.ci_hi < 0).sum())); put(f"int_{dx}_n_pos_sig", int((g.ci_lo > 0).sum()))

# ---- cross-checks
r42 = rec[(rec.seed == 42) & (rec.method == "erm")].copy()
basis = set(B8)
r42["key"] = r42.lead_names.map(lambda s: ",".join(sorted(s.split(","))))
ex42 = pd.read_csv("/home/claude/ex/ex.csv")
ex42["key"] = ex42.lead_names.map(lambda s: ",".join(sorted(s.split(","))))
sh = r42[r42.lead_names.map(lambda s: set(s.split(",")) <= basis)]
mm = sh.merge(ex42, on=["fold", "key", "class_index"], suffixes=("_27", "_255"))
put("xcheck_n_masks", int(sh.mask_id.nunique())); put("xcheck_pairs", int(mm.auprc_27.notna().sum()))
put("xcheck_max_abs", float((mm.auprc_27 - mm.auprc_255).abs().max()))
# basis-8 vs full-12 (derived limb leads add nothing?)
f12_42 = rec[(rec.method == "erm") & rec.seed.isin(EX_SEEDS) & (rec.mask_id == "full_12") & rec.class_code.isin(DX)].groupby(["fold", "class_code"]).auprc.mean()
b8_42 = ex[(ex.code == 255) & ex.class_code.isin(DX)].set_index(["fold", "class_code"]).auprc
dd = (b8_42 - f12_42.loc[b8_42.index]).abs()
ddx = pd.Series([DX[c] for c in dd.index.get_level_values(1)], index=dd.index)
keep = [(ddx[i], i[0]) not in EXCL for i in dd.index]
sd_ = (b8_42 - f12_42.loc[b8_42.index])[keep]
put("basis8_vs_full12_max", float(sd_.abs().max())); put("basis8_vs_full12_median", float(sd_.abs().median()))
put("basis8_minus_full12_lo", float(sd_.min())); put("basis8_minus_full12_hi", float(sd_.max()))
for dx in DXORD:
    put(f"basis8_auprc_{dx}", float(np.mean([V32[(dx, f)][255] for f in FOLDS if (dx, f) in V32])))
    for i, l in enumerate(B8):
        put(f"single_{dx}_{l}", float(np.mean([V32[(dx, f)][1 << i] for f in FOLDS if (dx, f) in V32])))

json.dump(K, open(f"{OUT}/key_numbers.json", "w"), indent=1, default=str)
print("done;", len(K), "key numbers")
