"""Independent checks of headline V8 numbers, recomputed from raw files without key_numbers.json,
plus a scan of the manuscript text for leftovers. Prints PASS/FAIL per check."""
import itertools
import json
import math
import re
import subprocess
from collections import Counter

import numpy as np
import pandas as pd

RES = "/home/claude/v81/results"
OUT = "/home/claude/v81/out"
ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


# ---------- manuscript text
txt = subprocess.run(["pandoc", "-t", "plain", "--wrap=none", f"{OUT}/ECG_V8.1_Manuscript.docx"], capture_output=True, text=True).stdout
txt_sup = subprocess.run(["pandoc", "-t", "plain", "--wrap=none", f"{OUT}/ECG_V8.1_Supplementary.docx"], capture_output=True, text=True).stdout
sup = subprocess.run(["pandoc", "-t", "plain", "--wrap=none", f"{OUT}/ECG_V8.1_Supplementary.docx"], capture_output=True, text=True).stdout
for nm, t in (("manuscript", re.sub(r"\$[^$]*\$", "", txt)), ("supplement", sup)):
    bad = [m for m in ["NaN", "undefined", "[object", "**", "_{", "^{", "{{", "Infinity"] if m in t]
    check(f"{nm}: no markup leftovers or missing values", not bad, ",".join(bad))
    check(f"{nm}: no stray asterisks", not re.search(r"\w\*|\*\w", t), re.findall(r".{12}\*.{12}", t)[:2])

# ---------- abstract length and highlights
abs_m = re.search(r"Abstract\s*(.*?)Keywords:", txt, re.S)
words = len([w for w in re.split(r"\s+", abs_m.group(1)) if re.search(r"[A-Za-z0-9]", w)])
check("abstract <= 250 words", words <= 250, f"{words} words incl. headings")
hl = re.search(r"Highlights\s*(.*?)Abstract", txt, re.S).group(1)
hls = [l.strip(" -•\t") for l in hl.splitlines() if l.strip(" -•\t")]
check("3-5 highlights, each <= 85 characters", 3 <= len(hls) <= 5 and all(len(h) <= 85 for h in hls), [len(h) for h in hls])

# ---------- citations: every [n] used, numbered in order of first appearance
body = txt.split("References")[0]
cites = []
for m in re.finditer(r"\[(\d+(?:[–,]\d+)*)\]", body):
    for part in m.group(1).split(","):
        if "–" in part:
            a, b = map(int, part.split("–")); cites += list(range(a, b + 1))
        else:
            cites.append(int(part))
first = list(dict.fromkeys(cites))
nref = len(re.findall(r"^\[\d+\]", txt.split("References")[-1], re.M))
check("citations numbered by first appearance", first == list(range(1, len(first) + 1)), f"{len(first)} cited")
check("every reference cited", set(first) == set(range(1, nref + 1)), f"{nref} in list")

# ---------- 72-checkpoint audit
CK = pd.read_csv(f"{RES}/S_checkpoints72.csv")
br = CK.selected_val < 0.20
check("28 of 72 non-functional, 7 per objective", br.sum() == 28 and (CK[br].method.value_counts() == 7).all())
check("text: 28 of 72", "disabled 28 of 72 checkpoints" in txt)
# seed stability recomputed from raw file
E3 = pd.read_csv("/home/claude/v8/new/exhaustive255_3seeds.csv")
check("3 seeds x 6 sources x 255 subsets x 26 classes", len(E3) == 3 * 6 * 255 * 26 and E3.auprc.notna().any())
gap = (CK[br].selected_val.max(), CK[~br].selected_val.min())
check("empty interval 0.158-0.261", f"{gap[0]:.3f}" == "0.158" and f"{gap[1]:.3f}" == "0.261" and "0.261 or more" in txt)
check("no BN-variance overlap", CK[br].bn_var_max.min() > CK[~br].bn_var_max.max())

# ---------- Table 1 support recomputed from the manifests
CODES = {"CRBBB": "713427006", "CLBBB": "733534002", "IAVB": "270492004", "NSR": "426783006", "PAC": "284470004"}
T1 = pd.read_csv(f"{RES}/T1_splits_support.csv")
allok = True
for f in T1.fold:
    df = pd.read_csv(f"/home/claude/up/core72_code_audit/lodo/holdout_{f}.csv")
    te = df[df.split == "test"]
    labs = te.labels_scored26.fillna("").astype(str).str.split("|")
    for d, c in CODES.items():
        n = int(sum(c in l for l in labs))
        if n != int(T1.loc[T1.fold == f, f"{d}_pos"].iloc[0]):
            allok = False; print("   mismatch", f, d, n)
    if len(df) != 87663:
        allok = False
check("Table 1 positives match manifests (all folds, 5 diagnoses); 87,663 records", allok)

# ---------- exhaustive analysis recomputed from Supplementary Data 2
E = pd.read_csv("/home/claude/v8/new/exhaustive255_3seeds.csv")
CODES5 = {713427006: "CRBBB", 733534002: "CLBBB", 270492004: "IAVB", 426783006: "NSR", 284470004: "PAC"}
E = E[E.class_code.isin(CODES5)].assign(dx=lambda d: d.class_code.map(CODES5))
E = E.groupby(["fold", "dx", "lead_names", "prevalence"], as_index=False)[["auprc", "auroc"]].mean()
assert len(E) == 7650
B8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
n = 8
code = lambda leads: sum(1 << B8.index(l) for l in leads.split(","))
E["code"] = E.lead_names.map(code)
pc = np.array([bin(c).count("1") for c in range(256)])
w = {k: math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)}
EXCL = {("NSR", "cpsc_extra"), ("CLBBB", "cpsc_extra")}
phi, R2c, R2l = {}, {}, {}
X = np.array([[c >> b & 1 for b in range(8)] for c in range(1, 256)], float)
Acnt = np.zeros((255, 8)); Acnt[np.arange(255), pc[1:] - 1] = 1
Aadd = np.c_[np.ones(255), X]
def r2(y, A):
    beta = np.linalg.lstsq(A, y, rcond=None)[0]; res = y - A @ beta
    return 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
for (d, f), g in E.groupby(["dx", "fold"]):
    if (d, f) in EXCL:
        continue
    v = np.zeros(256); v[g.code.values] = g.auprc.values; v[0] = g.prevalence.iloc[0]
    phi[(d, f)] = np.array([sum(w[pc[S]] * (v[S | 1 << i] - v[S]) for S in range(256) if not S >> i & 1) for i in range(8)])
    assert abs(phi[(d, f)].sum() - (v[255] - v[0])) < 1e-9
    R2c[(d, f)], R2l[(d, f)] = r2(v[1:], Acnt), r2(v[1:], Aadd)
PO = pd.read_csv(f"{RES}/T4_shapley_pooled.csv")
topval = {}
for d in ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"]:
    srcs = [f for (dd, f) in phi if dd == d]
    pooled = np.mean([phi[(d, f)] for f in srcs], 0); topval[d] = pooled.max()
    top = B8[int(np.argmax(pooled))]
    ref = PO[PO.dx == d].set_index("lead").shapley.reindex(B8).values
    check(f"{d}: pooled Shapley recomputed (top {top} {pooled.max():.3f})", np.allclose(pooled, ref, atol=1e-9) and f"{pooled.max():.3f}" in txt)
    gain = np.median([R2l[(d, f)] - R2c[(d, f)] for f in srcs])
    check(f"{d}: median clean R2 gain {gain:.2f} appears in Supplementary Table S7", f"{gain:.2f}" in txt_sup)
    # Kendall's W
    Rk = np.array([pd.Series(phi[(d, f)]).rank().values for f in srcs]); m_, k_ = Rk.shape
    W = 12 * ((Rk.sum(0) - m_ * (k_ + 1) / 2) ** 2).sum() / (m_ ** 2 * (k_ ** 3 - k_))
    check(f"{d}: Kendall's W {W:.2f} appears in text", f"{W:.2f}" in txt)

check("Discussion 4.3: single-lead maxima for NSR/PAC vs CRBBB V1", f"at most {topval['NSR']:.3f} and {topval['PAC']:.3f} AUPRC, against {topval['CRBBB']:.3f} for V1" in txt)

# ---------- reproducibility headline (abstract)
T3 = pd.read_csv(f"{RES}/T3_reproducibility_decomposition.csv")
o = T3[(T3.version == "original") & (T3.dx == "CRBBB")].seed_x_mask.iloc[0]
r = T3[(T3.version == "recalibrated") & (T3.dx == "CRBBB")].seed_x_mask.iloc[0]
check(f"CRBBB seed x lead set {o:.1f}% -> {r:.1f}% reported in Supplementary Table S9", f"{o:.1f} → {r:.1f}" in txt_sup)
comps = ["source", "count", "identity_within_count", "source_x_count", "source_x_identity", "seed_offset", "seed_x_mask"]
check("variance components sum to 100%", np.allclose(T3[comps].sum(1), 100, atol=1e-6))

# ---------- repair
P9 = pd.read_csv(f"{RES}/S_phase9_recal18.csv")
check("all 18 ERM runs repaired to 0.39-0.52", P9.recal_val_macro_auprc.min() > 0.39 and len(P9) == 18 and "0.39–0.52" in txt)
# clean retrain: recompute median Spearman from raw clean file vs seed-42 repaired
from scipy.stats import spearmanr
C = pd.read_csv("/home/claude/v8/new/clean255_per_class.csv"); R42 = E3[E3.seed == 42]
rh = []
for f_ in C.fold.unique():
    for code in CODES5:
        c = C[(C.fold == f_) & (C.class_code == code)]; r_ = R42[(R42.fold == f_) & (R42.class_code == code)]
        def g_(df):
            d_ = df[df.mask_id.str.match(r"b\d{3}")]; v = np.zeros(256); v[d_.mask_id.str[1:].astype(int).values] = d_.auprc.values; v[0] = d_.prevalence.iloc[0]; return v
        vc, vr = g_(c), g_(r_)
        sc = np.array([sum(w[pc[S]] * (vc[S | 1 << i] - vc[S]) for S in range(256) if not S >> i & 1) for i in range(8)])
        sr = np.array([sum(w[pc[S]] * (vr[S | 1 << i] - vr[S]) for S in range(256) if not S >> i & 1) for i in range(8)])
        rh.append(spearmanr(sc, sr)[0])
check(f"clean vs repaired median rho {np.median(rh):.2f} in abstract", f"median Spearman ρ {np.median(rh):.2f}" in txt)
# seed stability: pooled top lead per seed
for d_ in ["CRBBB", "CLBBB", "IAVB"]:
    tops = []
    for sd in [42, 123, 2026]:
        g3 = E3[(E3.seed == sd) & (E3.class_code == [k for k, v in CODES5.items() if v == d_][0])]
        P_ = []
        for f_, gg in g3.groupby("fold"):
            if (d_, f_) in EXCL: continue
            v = np.zeros(256); v[gg.mask_id.str[1:].astype(int).values] = gg.auprc.values; v[0] = gg.prevalence.iloc[0]
            P_.append([sum(w[pc[S]] * (v[S | 1 << i] - v[S]) for S in range(256) if not S >> i & 1) for i in range(8)])
        tops.append(B8[int(np.argmax(np.mean(P_, 0)))])
    check(f"{d_}: same pooled top lead in all seeds ({'/'.join(tops)}) and stated in Table 3", len(set(tops)) == 1 and "/".join(tops) in txt)

# Georgia CRBBB: clean vs repaired leading leads and margins, recomputed
def phi_of(df):
    d_ = df[df.mask_id.str.match(r"b\d{3}")]; v = np.zeros(256); v[d_.mask_id.str[1:].astype(int).values] = d_.auprc.values; v[0] = d_.prevalence.iloc[0]
    return np.array([sum(w[pc[S]] * (v[S | 1 << i] - v[S]) for S in range(256) if not S >> i & 1) for i in range(8)])
gc = phi_of(C[(C.fold == "georgia") & (C.class_code == 713427006)]); gr = phi_of(R42[(R42.fold == "georgia") & (R42.class_code == 713427006)])
mc, mr = np.sort(gc)[-1] - np.sort(gc)[-2], np.sort(gr)[-1] - np.sort(gr)[-2]
check(f"Georgia CRBBB: repaired {B8[gr.argmax()]} vs clean {B8[gc.argmax()]}, margins {mr:.3f}/{mc:.3f} stated",
      f"margins of {mr:.3f} and {mc:.3f} AUPRC" in txt and f"ranked lead {B8[gr.argmax()]} first and the clean model {B8[gc.argmax()]}" in txt)

# half-precision bootstrap: deviation from full precision on the original sample, per seed and seed-averaged
E3c = E3[E3.class_code.isin(CODES5)].copy(); E3c["code"] = E3c.lead_names.map(lambda leads: sum(1 << B8.index(l) for l in leads.split(",")))
cmap = E3c.drop_duplicates("class_index").set_index("class_index").class_code.to_dict()
dev1, devA = [], []
for f_ in sorted(E3c.fold.unique()):
    Vs = {}
    for sd in [42, 123, 2026]:
        z = np.load(f"/home/claude/ex/boot_{f_}.npz" if sd == 42 else f"/home/claude/ex/boot_{f_}_s{sd}.npz")
        for j, c in enumerate(z["class_index"]):
            cc = cmap.get(int(c))
            if cc is None or (CODES5[cc], f_) in EXCL: continue
            g = E3c[(E3c.seed == sd) & (E3c.fold == f_) & (E3c.class_code == cc)]
            v = np.full(256, np.nan); v[g.code.values] = g.auprc.values
            dev1.append(np.nanmax(np.abs(z["V"][j][0, 1:] - v[1:]))); Vs.setdefault(cc, []).append((z["V"][j][0, 1:], v[1:]))
    for cc, lst in Vs.items():
        devA.append(np.nanmax(np.abs(np.mean([a for a, _ in lst], 0) - np.mean([b for _, b in lst], 0))))
check(f"half precision: max deviation {max(dev1):.3f} per seed, {max(devA):.3f} seed-averaged, as stated",
      f"{max(dev1):.3f} for a single seed and {max(devA):.3f} after averaging over seeds" in txt)


# ---------- V8.2: ranking comparison and selection transfer, recomputed independently from the seed-averaged CSV
from itertools import combinations
E3s = E3[E3.class_code.isin(CODES5)].copy()
E3s["bits"] = E3s.lead_names.map(lambda x: sum(1 << B8.index(l) for l in x.split(",")))
gm = {}
for (f_, cc), g in E3s.groupby(["fold", "class_code"]):
    d_ = CODES5[cc]
    if (d_, f_) in EXCL: continue
    assert g.seed.nunique() == 3 and len(g) == 3 * 255
    m_ = g.groupby("bits").auprc.mean()   # average the three seeds here, independently of make_seed_average.py
    v = dict(zip(m_.index, m_.values)); v[0] = g.prevalence.iloc[0]; gm[(d_, f_)] = v
def shap_v(v):
    out = np.zeros(8)
    for i in range(8):
        for S in range(256):
            if S >> i & 1: continue
            s_ = bin(S).count("1"); out[i] += math.factorial(s_) * math.factorial(7 - s_) / math.factorial(8) * (v[S | 1 << i] - v[S])
    return out
reg_sh2, reg_fx2 = [], {}
best_pair = {}
for d_ in ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"]:
    src = sorted(f_ for (dd, f_) in gm if dd == d_)
    pairs = list(combinations(range(8), 2))
    pooled = {pr: np.mean([gm[(d_, f_)][(1 << pr[0]) | (1 << pr[1])] for f_ in src]) for pr in pairs}
    bp = max(pairs, key=pooled.get); best_pair[d_] = ",".join(B8[i] for i in bp)
    for s_ in src:
        sc = np.mean([shap_v(gm[(d_, f_)]) for f_ in src if f_ != s_], 0)
        top = np.argsort(-sc, kind="stable")[:2]
        v = gm[(d_, s_)]; best = max(v[(1 << a) | (1 << b)] for a, b in pairs)
        reg_sh2.append(best - v[(1 << int(top[0])) | (1 << int(top[1]))])
        reg_fx2.setdefault(d_, []).append(best - v[0b11])
check(f"selection transfer: Shapley-chosen pairs {np.mean(reg_sh2):.3f} below best pair (abstract)", f"averaged {np.mean(reg_sh2):.3f} AUPRC below the best pair" in txt)
check(f"fixed pair I,II mean regret for CLBBB {np.mean(reg_fx2['CLBBB']):.2f} (abstract, highlight, results)",
      f"the fixed pair I, II lost {np.mean(reg_fx2['CLBBB']):.2f} for left bundle-branch block" in txt and f"its mean regret was {np.mean(reg_fx2['CLBBB']):.2f} AUPRC for CLBBB" in txt)
check(f"best pairs {best_pair} stated", best_pair == {"CRBBB": "I,V1", "CLBBB": "V2,V6", "IAVB": "II,V1", "NSR": "I,II", "PAC": "I,II"}
      and "I and V1 for CRBBB, V2 and V6 for CLBBB, II and V1 for IAVB, and I and II for NSR and PAC" in txt)
print(f"\n{sum(ok)}/{len(ok)} checks passed")
