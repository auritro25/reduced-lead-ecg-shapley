"""V8.2 (AIIM): compare Shapley lead ranking with simpler lead-ranking methods, using the existing 255-subset games.

Methods (all computed from the same game v(S) = AUPRC with lead subset S, per held-out source and diagnosis):
  stand-alone   v({i}) - v(empty)                 (single-lead performance)
  leave-one-out v(N) - v(N \\ {i})                 (removal from the full 8-lead set)
  greedy        order in which forward selection adds lead i (first added = most important)
  shapley       exact Shapley value

Evaluations
  (a) cross-source agreement: Kendall's W of each method's lead ranking across held-out sources (seed-averaged games)
  (b) cross-seed stability: Kendall's W between the three seeds' rankings within each source (median over sources)
  (c) transfer of lead selection: for each held-out source s and k in {1,2,3,4}, rank leads with the method on the
      OTHER sources (mean of their per-source scores; greedy = forward selection on the mean game of the other
      sources), keep the top k, and score that subset in s. Regret = best k-subset AUPRC in s - chosen AUPRC.
      Also scored: the fixed 2-lead and 3-lead sets of the PhysioNet/CinC Challenge 2021 (I, II and I, II, V2),
      which consist of independent leads only.
  (d) paired Wilcoxon signed-rank tests of regret across the source-diagnosis cells (exploratory, post hoc).
Outputs: results/S_ranking_comparison.csv, S_selection_transfer.csv, S_best_subsets.csv; keys in key_numbers.json.
"""
import itertools
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

RES = os.environ.get("V8_OUT", "/home/claude/v81/results")
EX3 = "/home/claude/ex3/ex.csv"
EXS = "/home/claude/v8/new/exhaustive255_3seeds.csv"
B8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
DXC = {713427006: "CRBBB", 733534002: "CLBBB", 270492004: "IAVB", 426783006: "NSR", 284470004: "PAC"}
DX = ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"]
EXCL = {("NSR", "cpsc_extra"), ("CLBBB", "cpsc_extra")}
N = 8
FULL = 255
W_SH = {s: math.factorial(s) * math.factorial(N - s - 1) / math.factorial(N) for s in range(N)}
PC = np.array([bin(m).count("1") for m in range(256)])


def code(leads):
    return sum(1 << B8.index(x) for x in leads.split(","))


def games(df):
    """dict (dx, fold) -> v[256] with v[0] = prevalence."""
    out = {}
    for (fo, cc), g in df[df.class_code.isin(DXC)].groupby(["fold", "class_code"]):
        d = DXC[cc]
        if (d, fo) in EXCL:
            continue
        v = np.full(256, np.nan)
        v[g.lead_names.map(code).values] = g.auprc.values
        v[0] = g.prevalence.iloc[0]
        assert not np.isnan(v).any()
        out[(d, fo)] = v
    return out


def shapley(v):
    return np.array([sum(W_SH[PC[S]] * (v[S | 1 << i] - v[S]) for S in range(256) if not S >> i & 1) for i in range(N)])


def standalone(v):
    return np.array([v[1 << i] - v[0] for i in range(N)])


def loo(v):
    return np.array([v[FULL] - v[FULL & ~(1 << i)] for i in range(N)])


def greedy_order(v):
    """score = N - position in forward selection (higher = added earlier)."""
    S, sc = 0, np.zeros(N)
    for pos in range(N):
        cand = [i for i in range(N) if not S >> i & 1]
        best = max(cand, key=lambda i: v[S | 1 << i])
        sc[best] = N - pos
        S |= 1 << best
    return sc


METHODS = {"Stand-alone": standalone, "Leave-one-out": loo, "Greedy forward": greedy_order, "Shapley": shapley}


def kendall_w(M):
    """M: m raters x n items (scores, higher = more important); average ranks for ties."""
    R = np.array([rankdata(-r) for r in M])
    m, n = R.shape
    Rs = R.sum(0)
    return float(12 * ((Rs - Rs.mean()) ** 2).sum() / (m ** 2 * (n ** 3 - n)))


def main():
    E3 = pd.read_csv(EX3)
    G = games(E3)
    ES = pd.read_csv(EXS)
    GS = {sd: games(ES[ES.seed == sd]) for sd in [42, 123, 2026]}
    K = json.load(open(f"{RES}/key_numbers.json"))
    rows, trows, brows = [], [], []
    for d in DX:
        srcs = sorted(f for (dd, f) in G if dd == d)
        for mname, fn in METHODS.items():
            # (a) cross-source agreement
            Wsrc = kendall_w(np.array([fn(G[(d, f)]) for f in srcs]))
            # (b) cross-seed stability, median over sources
            Wseed = float(np.median([kendall_w(np.array([fn(GS[sd][(d, f)]) for sd in GS])) for f in srcs]))
            rows.append(dict(dx=d, method=mname, n_sources=len(srcs), W_across_sources=Wsrc, median_W_across_seeds=Wseed))
        # (c) transfer of lead selection
        for s in srcs:
            others = [f for f in srcs if f != s]
            vo = np.mean([G[(d, f)] for f in others], 0)
            v = G[(d, s)]
            for k in [1, 2, 3, 4]:
                best = max((S for S in range(1, 256) if PC[S] == k), key=lambda S: v[S])
                for mname, fn in METHODS.items():
                    if mname == "Greedy forward":
                        sc = greedy_order(vo)
                    else:
                        sc = np.mean([fn(G[(d, f)]) for f in others], 0)
                    top = np.argsort(-sc, kind="stable")[:k]
                    S = sum(1 << int(i) for i in top)
                    trows.append(dict(dx=d, held_out=s, k=k, method=mname, subset=",".join(B8[i] for i in sorted(top)),
                                      auprc=v[S], best_auprc=v[best], best_subset=",".join(B8[i] for i in range(N) if best >> i & 1),
                                      regret=v[best] - v[S]))
                std = {2: ["I", "II"], 3: ["I", "II", "V2"]}.get(k)
                if std:
                    S = sum(1 << B8.index(x) for x in std)
                    trows.append(dict(dx=d, held_out=s, k=k, method="Challenge 2021 set", subset=",".join(std), auprc=v[S],
                                      best_auprc=v[best], best_subset=",".join(B8[i] for i in range(N) if best >> i & 1),
                                      regret=v[best] - v[S]))
        # best subsets per size on the pooled (source-averaged) game
        vp = np.mean([G[(d, f)] for f in srcs], 0)
        for k in range(1, 9):
            cands = sorted((S for S in range(1, 256) if PC[S] == k), key=lambda S: -vp[S])
            b = cands[0]
            brows.append(dict(dx=d, k=k, best_subset=",".join(B8[i] for i in range(N) if b >> i & 1), pooled_auprc=vp[b],
                              median_subset_auprc=float(np.median([vp[S] for S in cands])), worst_auprc=vp[cands[-1]],
                              full8_auprc=vp[FULL]))
    R, T, B = pd.DataFrame(rows), pd.DataFrame(trows), pd.DataFrame(brows)
    R.to_csv(f"{RES}/S_ranking_comparison.csv", index=False)
    T.to_csv(f"{RES}/S_selection_transfer.csv", index=False)
    B.to_csv(f"{RES}/S_best_subsets.csv", index=False)
    # summary keys
    for m in METHODS:
        r = R[R.method == m]
        K[f"rk_{m}_Wsrc_mean"] = float(r.W_across_sources.mean())
        K[f"rk_{m}_Wseed_mean"] = float(r.median_W_across_seeds.mean())
        for d in DX:
            K[f"rk_{m}_{d}_Wsrc"] = float(r[r.dx == d].W_across_sources.iloc[0])
            K[f"rk_{m}_{d}_Wseed"] = float(r[r.dx == d].median_W_across_seeds.iloc[0])
    for m in list(METHODS) + ["Challenge 2021 set"]:
        for k in [1, 2, 3, 4]:
            t = T[(T.method == m) & (T.k == k)]
            if len(t):
                K[f"sel_{m}_k{k}_regret_mean"] = float(t.regret.mean())
                K[f"sel_{m}_k{k}_regret_median"] = float(t.regret.median())
                K[f"sel_{m}_k{k}_n"] = int(len(t))
    # (d) paired tests and headline numbers
    def piv(k):
        return T[T.k == k].pivot_table(index=["dx", "held_out"], columns="method", values="regret")
    P2 = piv(2)
    ps = {m: float(wilcoxon(P2[m], P2["Challenge 2021 set"]).pvalue) for m in METHODS}
    K["sel_k2_vs_fixed_max_p"] = max(ps.values())
    K["sel_k2_vs_fixed_n_better_min"] = int(min((P2[m] < P2["Challenge 2021 set"]).sum() for m in METHODS))
    K["sel_k2_vs_fixed_n_worse_max"] = int(max((P2[m] > P2["Challenge 2021 set"]).sum() for m in METHODS))
    K["sel_n_cells"] = int(len(P2))
    pp = []
    for k in [2, 3, 4]:
        Pk = piv(k)
        for m in ["Greedy forward", "Leave-one-out", "Stand-alone"]:
            pp.append(float(wilcoxon(Pk["Shapley"], Pk[m]).pvalue))
    K["sel_shapley_vs_others_k234_min_p"] = min(pp)
    P1 = piv(1)
    K["sel_k1_shapley_vs_loo_p"] = float(wilcoxon(P1["Shapley"], P1["Leave-one-out"]).pvalue)
    K["sel_k1_shapley_vs_sa_p"] = float(wilcoxon(P1["Shapley"], P1["Stand-alone"]).pvalue)
    P3 = piv(3)
    K["sel_k3_shapley_vs_fixed_p"] = float(wilcoxon(P3["Shapley"], P3["Challenge 2021 set"]).pvalue)
    fx = T[(T.k == 2) & (T.method == "Challenge 2021 set")]
    for d in DX:
        K[f"sel_fixed_k2_{d}_regret_mean"] = float(fx[fx.dx == d].regret.mean())
        K[f"sel_shapley_k2_{d}_regret_mean"] = float(T[(T.k == 2) & (T.method == "Shapley") & (T.dx == d)].regret.mean())
    w = fx.loc[fx.regret.idxmax()]
    K["sel_fixed_k2_worst"] = [w.dx, w.held_out, float(w.auprc), w.best_subset, float(w.best_auprc), float(w.regret)]
    for d in DX:
        b = B[(B.dx == d) & (B.k == 2)].iloc[0]
        K[f"best2_{d}"] = [b.best_subset, float(b.pooled_auprc), float(b.full8_auprc), float(b.worst_auprc)]
    json.dump(K, open(f"{RES}/key_numbers.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 200)
    print(R.pivot(index="dx", columns="method", values="W_across_sources").round(2))
    print(R.pivot(index="dx", columns="method", values="median_W_across_seeds").round(2))
    print(T.groupby(["k", "method"]).regret.agg(["mean", "median", "max", "count"]).round(4))
    print(B[B.k <= 4].round(3).to_string())


if __name__ == "__main__":
    main()
