"""V8.1: three-seed exhaustive analysis (Shapley stability across training seeds)."""
import math, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
E = pd.read_csv('/home/claude/v8/new/exhaustive255_3seeds.csv')
CODES = {713427006: "CRBBB", 733534002: "CLBBB", 270492004: "IAVB", 426783006: "NSR", 284470004: "PAC"}
DX = ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"]; B8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
FOLDS = ["chapman_shaoxing", "cpsc2018", "cpsc_extra", "georgia", "ningbo", "ptbxl"]; SEEDS = [42, 123, 2026]
EX = {("NSR", "cpsc_extra"), ("CLBBB", "cpsc_extra")}
n = 8; w = {k: math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)}
pc = np.array([bin(c).count("1") for c in range(256)])
X = np.array([[c >> b & 1 for b in range(8)] for c in range(1, 256)], float)
Acnt = np.zeros((255, 8)); Acnt[np.arange(255), pc[1:] - 1] = 1; Aadd = np.c_[np.ones(255), X]
def r2(y, A):
    b = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ b; return 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
def shap(v): return np.array([sum(w[pc[S]] * (v[S | 1 << i] - v[S]) for S in range(256) if not S >> i & 1) for i in range(8)])
def kendall_w(M):  # rows = raters, cols = items
    R = np.array([rankdata(r) for r in M]); m, k = R.shape
    return 12 * ((R.sum(0) - m * (k + 1) / 2) ** 2).sum() / (m ** 2 * (k ** 3 - k))
E = E[E.class_code.isin(CODES)].copy(); E["dx"] = E.class_code.map(CODES)
E["code"] = E.mask_id.str[1:].astype(int)
games, phi = {}, {}
for (d, f, s), g in E.groupby(["dx", "fold", "seed"]):
    if (d, f) in EX: continue
    v = np.zeros(256); v[g.code.values] = g.auprc.values; v[0] = g.prevalence.iloc[0]
    games[(d, f, s)] = v; phi[(d, f, s)] = shap(v)
rows, src_rows, K = [], [], {}
for d in DX:
    srcs = [f for f in FOLDS if (d, f) not in EX]
    # per-source agreement across seeds
    Ws, tops_match = [], 0
    for f in srcs:
        M = np.array([phi[(d, f, s)] for s in SEEDS]); Ws.append(kendall_w(M))
        tops = [B8[np.argmax(r)] for r in M]; tops_match += len(set(tops)) == 1
        rho = [spearmanr(M[i], M[j])[0] for i, j in ((0, 1), (0, 2), (1, 2))]
        src_rows.append(dict(dx=d, fold=f, W_seeds=kendall_w(M), rho_min=min(rho), tops="/".join(tops), same_top=len(set(tops)) == 1))
    # pooled per seed
    pooled = {s: np.mean([phi[(d, f, s)] for f in srcs], 0) for s in SEEDS}
    seed_tops = [B8[np.argmax(pooled[s])] for s in SEEDS]
    P = np.mean([pooled[s] for s in SEEDS], 0); sd = np.std([pooled[s] for s in SEEDS], 0, ddof=1)
    # seed-averaged games -> R2 and cross-source W
    r2g = [r2(np.mean([games[(d, f, s)] for s in SEEDS], 0)[1:], Aadd) - r2(np.mean([games[(d, f, s)] for s in SEEDS], 0)[1:], Acnt) for f in srcs]
    r2c = [r2(np.mean([games[(d, f, s)] for s in SEEDS], 0)[1:], Acnt) for f in srcs]
    r2l = [r2(np.mean([games[(d, f, s)] for s in SEEDS], 0)[1:], Aadd) for f in srcs]
    phi_avg = {f: np.mean([phi[(d, f, s)] for s in SEEDS], 0) for f in srcs}
    Wsrc = kendall_w(np.array([phi_avg[f] for f in srcs]))
    top_each = [B8[np.argmax(phi_avg[f])] for f in srcs]
    order = [B8[i] for i in np.argsort(-P)]
    gain = np.mean([np.mean([games[(d, f, s)] for s in SEEDS], 0)[255] - games[(d, f, 42)][0] for f in srcs])
    rows.append(dict(dx=d, seed_tops="/".join(seed_tops), stable_top=len(set(seed_tops)) == 1, top=order[0], second=order[1],
                     phi_top=P.max(), phi_top_seed_sd=sd[np.argmax(P)], share_top=P.max() / gain, order=",".join(order),
                     median_W_seeds=np.median(Ws), n_src_W_ge_0p7=sum(x >= 0.7 for x in Ws), n_src=len(srcs),
                     n_src_same_top=tops_match, W_sources_3seed=Wsrc, top_in_sources=sum(t == order[0] for t in top_each),
                     r2_count=np.median(r2c), r2_leads=np.median(r2l), r2_gain=np.median(r2g), r2_gain_pos=sum(x > 0 for x in r2g)))
    for i, l in enumerate(B8):
        K[f"{d}_{l}_phi3"] = float(P[i]); K[f"{d}_{l}_sd3"] = float(sd[i])
R = pd.DataFrame(rows); S = pd.DataFrame(src_rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(3).to_string()); print(); print(S.round(2).to_string())
R.to_csv('/home/claude/v8/new/three_seed_summary.csv', index=False); S.to_csv('/home/claude/v8/new/three_seed_by_source.csv', index=False)
