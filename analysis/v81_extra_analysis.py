"""V8.1 additions: seed stability (3 seeds), clean retrain vs repaired, gradient and zero-fill comparisons.
Run after v8_analysis.py / v8_analysis_extra.py with V8_OUT pointing to the V8.1 results folder.
Adds keys to key_numbers.json and writes supplementary tables."""
import json, math, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata

RES = os.environ.get("V8_OUT", "/home/claude/v81/results")
NEW = "/home/claude/v8/new"
K = json.load(open(f"{RES}/key_numbers.json"))
def put(k, v): K[k] = v.item() if hasattr(v, "item") else v

DXC = {713427006: "CRBBB", 733534002: "CLBBB", 270492004: "IAVB", 426783006: "NSR", 284470004: "PAC"}
DX = ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"]; B8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
FOLDS = ["chapman_shaoxing", "cpsc2018", "cpsc_extra", "georgia", "ningbo", "ptbxl"]; SEEDS = [42, 123, 2026]
EX = {("NSR", "cpsc_extra"), ("CLBBB", "cpsc_extra")}
n = 8; w = {k: math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)}
pc = np.array([bin(c).count("1") for c in range(256)])
M = np.zeros((8, 256))
for i in range(8):
    for S in range(256):
        if not S >> i & 1:
            M[i, S | 1 << i] += w[pc[S]]; M[i, S] -= w[pc[S]]
def kendall_w(P):
    R = np.array([rankdata(r) for r in P]); m, k = R.shape
    return 12 * ((R.sum(0) - m * (k + 1) / 2) ** 2).sum() / (m ** 2 * (k ** 3 - k))
def games(df):
    d = df[df.mask_id.str.match(r"b\d{3}")].copy(); d["code"] = d.mask_id.str[1:].astype(int)
    v = np.zeros(256); v[d.code.values] = d.auprc.values; v[0] = d.prevalence.iloc[0]; return v

# ------------------------------------------------------------ (a) stability across training seeds
E = pd.read_csv(f"{NEW}/exhaustive255_3seeds.csv"); E = E[E.class_code.isin(DXC)].assign(dx=lambda d: d.class_code.map(DXC))
phi = {}
for (d, f, s), g in E.groupby(["dx", "fold", "seed"]):
    if (d, f) not in EX:
        phi[(d, f, s)] = games(g) @ M.T
rows = []
for d in DX:
    srcs = [f for f in FOLDS if (d, f) not in EX]
    Ws, same = [], 0
    for f in srcs:
        P = np.array([phi[(d, f, s)] for s in SEEDS]); Wv = kendall_w(P)
        tops = [B8[np.argmax(r)] for r in P]; Ws.append(Wv); same += len(set(tops)) == 1
        rows.append(dict(dx=d, fold=f, W_across_seeds=Wv, top_seed42=tops[0], top_seed123=tops[1], top_seed2026=tops[2],
                         same_top=len(set(tops)) == 1))
    seed_tops = [B8[np.argmax(np.mean([phi[(d, f, s)] for f in srcs], 0))] for s in SEEDS]
    put(f"seeds_{d}_tops", seed_tops); put(f"seeds_{d}_stable", len(set(seed_tops)) == 1)
    put(f"seeds_{d}_medW", float(np.median(Ws))); put(f"seeds_{d}_nW07", int(sum(x >= 0.7 for x in Ws)))
    put(f"seeds_{d}_nsrc", len(srcs)); put(f"seeds_{d}_same_top_src", int(same))
    pooled_by_seed = np.array([np.mean([phi[(d, f, s)] for f in srcs], 0) for s in SEEDS])
    top = int(np.argmax(pooled_by_seed.mean(0)))
    put(f"seeds_{d}_top_sd", float(pooled_by_seed[:, top].std(ddof=1)))
    put(f"seeds_{d}_top_range", [float(pooled_by_seed[:, top].min()), float(pooled_by_seed[:, top].max())])
pd.DataFrame(rows).to_csv(f"{RES}/S_seed_stability_by_source.csv", index=False)
# NSR / PAC: I vs II by seed
for d in ["NSR", "PAC"]:
    srcs = [f for f in FOLDS if (d, f) not in EX]
    put(f"seeds_{d}_I_II", [[float(np.mean([phi[(d, f, s)][0] for f in srcs])), float(np.mean([phi[(d, f, s)][1] for f in srcs]))] for s in SEEDS])

# ------------------------------------------------------------ (b) clean retrain vs repaired (seed 42)
C = pd.read_csv(f"{NEW}/clean255_per_class.csv"); R42 = E[E.seed == 42]
A = pd.read_csv(f"{NEW}/clean_audit.csv")
cr = []
for f in sorted(C.fold.unique()):
    for code, d in DXC.items():
        c = C[(C.fold == f) & (C.class_code == code)]; r = R42[(R42.fold == f) & (R42.class_code == code)]
        if c.positives.iloc[0] < 50:
            continue
        vc, vr = games(c), games(r); sc, sr = vc @ M.T, vr @ M.T
        X = np.array([[cc >> b & 1 for b in range(8)] for cc in range(1, 256)], float)
        Acnt = np.zeros((255, 8)); Acnt[np.arange(255), pc[1:] - 1] = 1; Aadd = np.c_[np.ones(255), X]
        def r2(y, AA):
            b = np.linalg.lstsq(AA, y, rcond=None)[0]; e = y - AA @ b; return 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
        oc, orr = np.argsort(-sc), np.argsort(-sr)
        cr.append(dict(fold=f, dx=d, positives=int(c.positives.iloc[0]), top_clean=B8[np.argmax(sc)], top_repaired=B8[np.argmax(sr)],
                       second_clean=B8[oc[1]], second_repaired=B8[orr[1]], margin_clean=float(sc[oc[0]] - sc[oc[1]]),
                       margin_repaired=float(sr[orr[0]] - sr[orr[1]]),
                       spearman=spearmanr(sc, sr)[0], r2_gain_clean=r2(vc[1:], Aadd) - r2(vc[1:], Acnt),
                       r2_gain_repaired=r2(vr[1:], Aadd) - r2(vr[1:], Acnt), auprc8_clean=vc[255], auprc8_repaired=vr[255],
                       auprc12_clean=float(c[c.mask_id == "full_12"].auprc.iloc[0])))
CR = pd.DataFrame(cr); CR.to_csv(f"{RES}/S_clean_vs_repaired.csv", index=False)
main3 = CR[CR.dx.isin(["CRBBB", "CLBBB", "IAVB"])]
put("clean_n_folds", int(CR.fold.nunique())); put("clean_n_cells", len(CR))
put("clean_top_match_main", int((main3.top_clean == main3.top_repaired).sum())); put("clean_n_main", len(main3))
put("clean_top_match_all", int((CR.top_clean == CR.top_repaired).sum()))
put("clean_rho_median", float(CR.spearman.median()))
for d in DX:
    put(f"clean_rho_{d}", float(CR[CR.dx == d].spearman.median()))
    put(f"clean_r2gain_{d}", float(CR[CR.dx == d].r2_gain_clean.median()))
put("clean_r2gain_pos_cells", int((CR.r2_gain_clean > 0).sum()))
dd = CR.auprc8_clean - CR.auprc8_repaired
put("clean_auprc_diff_median", float(dd.median())); put("clean_auprc_diff_lo", float(dd.min())); put("clean_auprc_diff_hi", float(dd.max()))
put("clean_val_lo", float(A.best_val_macro_auprc.min())); put("clean_val_hi", float(A.best_val_macro_auprc.max()))
put("clean_bnvar_lo", float(A.bn_running_var_max.min())); put("clean_bnvar_hi", float(A.bn_running_var_max.max()))
put("clean_epochs_below_0p10", int(A.epochs_val_below_0p10.sum()))
tl = int(A.train_leads_marked_missing.sum()); tr = int(A.train_records.sum())
put("clean_train_leads_missing_pct", 100 * tl / (12 * tr)); put("clean_train_records_any_missing_pct", 100 * A.train_records_with_missing_lead.sum() / tr)
put("clean_test_all_invalid", {r.fold: int(r.test_records_all_leads_invalid) for r in A.itertuples()})
mm = CR[(CR.fold == "georgia") & (CR.dx == "CRBBB")].iloc[0]
put("clean_georgia_crbbb", [mm.top_repaired, mm.top_clean])

# ------------------------------------------------------------ (c) gradient attribution vs Shapley (seed 42, repaired)
G = pd.read_csv(f"{NEW}/gradient_attribution_all.csv")
SB42 = pd.read_csv("/home/claude/v8/results/S_shapley_by_source.csv")   # seed-42 per-source Shapley (same models)
grows = []
for m in ["integrated_gradients", "gradient_x_input"]:
    for d in DX:
        srcs = [f for f in FOLDS if (d, f) not in EX]
        rhos, match, pg, ps = [], 0, [], []
        for f in srcs:
            g = G[(G.method == m) & (G.dx == d) & (G.fold == f)].set_index("lead").share8.reindex(B8).values
            s = SB42[(SB42.dx == d) & (SB42.fold == f)].set_index("lead").shapley.reindex(B8).values
            rhos.append(spearmanr(g, s)[0]); match += B8[np.argmax(g)] == B8[np.argmax(s)]; pg.append(g); ps.append(s)
        pg, ps = np.mean(pg, 0), np.mean(ps, 0)
        grows.append(dict(method=m, dx=d, top_gradient=B8[np.argmax(pg)], top_shapley=B8[np.argmax(ps)],
                          rho_pooled=spearmanr(pg, ps)[0], rho_source_median=float(np.median(rhos)), top_match_sources=match, n_sources=len(srcs),
                          **{f"share_{l}": pg[i] for i, l in enumerate(B8)}))
GR = pd.DataFrame(grows); GR.to_csv(f"{RES}/S_gradient_vs_shapley.csv", index=False)
for r in GR.itertuples():
    put(f"ex42_{r.dx}_top", r.top_shapley)
    tag = "ig" if r.method == "integrated_gradients" else "gx"
    put(f"grad_{tag}_{r.dx}_top", r.top_gradient); put(f"grad_{tag}_{r.dx}_rho", float(r.rho_pooled))
    put(f"grad_{tag}_{r.dx}_match", [int(r.top_match_sources), int(r.n_sources)])
der = G[G.lead.isin(["III", "aVR", "aVL", "aVF"])].groupby(["method", "dx", "fold"]).share12.sum().groupby(["method", "dx"]).mean()
put("grad_derived_share_lo", float(der.min())); put("grad_derived_share_hi", float(der.max()))
put("grad_min_records", int(G.n_records.min()))

# ------------------------------------------------------------ (d) leave-one-lead-out: removed vs zero-filled
L = pd.read_csv(f"{NEW}/leave_one_out_all.csv")
L = L[[(d, f) not in EX for d, f in zip(L.dx, L.fold)]]
P = L.pivot_table(index=["fold", "dx", "lead"], columns="how", values="drop").reset_index()
put("loo_median_mask", float(P["mask"].median())); put("loo_median_zero", float(P["zero"].median()))
q = P.groupby(["dx", "lead"])[["mask", "zero"]].mean().reset_index(); q.to_csv(f"{RES}/S_leave_one_out_mask_vs_zero.csv", index=False)
for d in DX:
    qq = q[q.dx == d]
    put(f"loo_{d}_rho", float(spearmanr(qq["mask"], qq["zero"])[0]))
    put(f"loo_{d}_mean_mask", float(qq["mask"].mean())); put(f"loo_{d}_mean_zero", float(qq["zero"].mean()))
put("loo_CRBBB_V1_mask", float(q[(q.dx == "CRBBB") & (q.lead == "V1")]["mask"].iloc[0]))
put("loo_CRBBB_V1_shapley42", float(SB42[(SB42.dx == "CRBBB") & (SB42.lead == "V1")].shapley.mean()))
ex1 = P[(P.fold == "cpsc2018") & (P.dx == "NSR") & (P.lead == "V2")].iloc[0]
put("loo_example_nsr_v2", [float(ex1["zero"]), float(ex1["mask"])])

# ------------------------------------------------------------ (e) half-precision resampling: deviation per seed (original sample)
Eall = pd.read_csv(f"{NEW}/exhaustive255_3seeds.csv")
Eall["code"] = Eall.lead_names.map(lambda ln: sum(1 << B8.index(x) for x in ln.split(",")))
cmap = Eall.drop_duplicates("class_index").set_index("class_index").class_code.to_dict()
devs = []
for sd in SEEDS:
    for fo in FOLDS:
        z = np.load(f"/home/claude/ex/boot_{fo}.npz" if sd == 42 else f"/home/claude/ex/boot_{fo}_s{sd}.npz")
        for j, c in enumerate(z["class_index"]):
            cc = cmap[int(c)]
            if cc not in DXC or (DXC[cc], fo) in EX: continue
            g = Eall[(Eall.seed == sd) & (Eall.fold == fo) & (Eall.class_code == cc)]
            v = np.full(256, np.nan); v[g.code.values] = g.auprc.values
            devs.append(np.abs(z["V"][j][0, 1:] - v[1:]))
devs = np.concatenate(devs)
put("boot_f16_max_abs_diff_perseed", float(np.nanmax(devs))); put("boot_f16_median_abs_diff_perseed", float(np.nanmedian(devs)))

json.dump(K, open(f"{RES}/key_numbers.json", "w"), indent=1, default=str)
print("V8.1 extra keys added;", len(K), "keys")
print(CR.round(3).to_string()); print(GR[["method", "dx", "top_gradient", "top_shapley", "rho_pooled", "rho_source_median", "top_match_sources"]].round(2).to_string())
