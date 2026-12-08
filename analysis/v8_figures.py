"""V8 figures. Reads /home/claude/v8/results and source CSVs; writes PNG (300 dpi) + PDF."""
import json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap

import os
RES = os.environ.get("V8_OUT", "/home/claude/v8/results"); FIG = os.environ.get("V8_FIG", "/home/claude/v8/figures")
import os; os.makedirs(FIG, exist_ok=True)
for f in ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"]:
    if os.path.exists(f): fm.fontManager.addfont(f)
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SEQ = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 150,
    "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
MM = 1 / 25.4
K = json.load(open(f"{RES}/key_numbers.json"))
DXORD = ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"]
B8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
def panel(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)
def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ================================================================== Fig 1: study design
fig, ax = plt.subplots(figsize=(190 * MM, 64 * MM)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 34)
boxes = [
    ("1  Data", ["Six PhysioNet/CinC sources:", "Chapman–Shaoxing, Ningbo,", "CPSC 2018, CPSC Extra,", "Georgia, PTB-XL (87,663)",
                 "Input: 10 s at 250 Hz", "Leave-one-source-out folds"]),
    ("2  Model and training", ["Shared CNN lead encoder", "+ lead-identity embedding", "+ 2-layer Transformer",
                               "Random lead subsets (1–12)", "drawn for every training ECG", "ERM: 6 folds × 3 seeds"]),
    ("3  Audit and repair", ["MAD scaling of near-flat", r"leads: |x| up to 3$\times$10$^{10}$", "Corrupted BatchNorm",
                             "statistics: 28/72 checkpoints", "Repair: clipped re-estimation;", "confirmed by clean retraining"]),
    ("4  Evaluation", ["27 fixed lead sets × 18 runs:", "agreement across seeds and", "sources; variance partition",
                       "All 255 subsets of I, II, V1–V6", "× 3 seeds: exact Shapley", "values, patient-level CIs"]),
]
w, gap, x0 = 22.6, 3.0, 0.5
for i, (title, lines) in enumerate(boxes):
    x = x0 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 1), w, 31, boxstyle="round,pad=0,rounding_size=1.2", fc="#f7f7f5", ec=AXIS, lw=0.6))
    ax.add_patch(Rectangle((x, 29.6), w, 2.4, fc=BLUE if i != 2 else ORANGE, ec="none"))
    ax.text(x + 1.2, 27.4, title, fontsize=7.8, fontweight="bold", va="top", color=INK)
    for j, l in enumerate(lines):
        ax.text(x + 1.2, 23.0 - j * 3.6, l, fontsize=6.4, va="top", color=INK2)
    if i < 3:
        ax.annotate("", xy=(x + w + gap - 0.3, 16.5), xytext=(x + w + 0.3, 16.5),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, mutation_scale=8))
save(fig, "Fig1_study_design")

# ================================================================== Fig 2: normalization failure
ck = pd.read_csv(f"{RES}/S_checkpoints72.csv"); hi = pd.read_csv(f"{RES}/S_val_histories72.csv")
p9 = pd.read_csv(f"{RES}/S_phase9_recal18.csv")
fig, axs = plt.subplots(1, 3, figsize=(190 * MM, 62 * MM), gridspec_kw=dict(wspace=0.38, width_ratios=[1.15, 1.15, 0.85]))
ax = axs[0]
erm = ck[ck.method == "erm"]
for _, r in erm.iterrows():
    h = hi[(hi.method == "erm") & (hi.fold == r.fold) & (hi.seed == r.seed)].sort_values("epoch")
    c = ORANGE if r.broken else BLUE
    ax.plot(h.epoch, h.val_macro_auprc, color=c, lw=1.0, alpha=0.85, solid_capstyle="round", zorder=2)
    ax.scatter([r.best_epoch], [r.selected_val], s=14, color=c, edgecolor="white", linewidth=0.8, zorder=3)
ax.set_xlim(0.7, 10.3); ax.set_ylim(0, 0.6); ax.set_xticks(range(1, 11))
ax.set_xlabel("Training epoch"); ax.set_ylabel("Validation macro-AUPRC (26 classes)")
ax.set_title("ERM validation curves (18 runs)", loc="left", color=INK)
panel(ax, "a")
ax = axs[1]
for st, c, lab in ((False, BLUE, f"Functional (n={int((~ck.broken).sum())})"), (True, ORANGE, f"Non-functional (n={int(ck.broken.sum())})")):
    d = ck[ck.broken == st]
    ax.scatter(d.bn_var_max, d.selected_val, s=16, color=c, edgecolor="white", linewidth=0.7, zorder=3)
ax.text(2e2, 0.56, f"{int((~ck.broken).sum())} functional", color=INK2, fontsize=6.8, va="center")
ax.text(1e7, 0.15, f"{int(ck.broken.sum())} non-functional", color=INK2, fontsize=6.8, va="center")
ax.set_xscale("log"); ax.set_xlim(3, 1e15); ax.set_ylim(0, 0.62)
ax.axhline(0.20, color=MUTED, lw=0.7, zorder=1); ax.text(1e15, 0.205, "0.20", ha="right", va="bottom", color=MUTED, fontsize=6.5)
ax.set_xlabel("Largest BatchNorm running variance (log scale)")
ax.set_ylabel("Selected validation macro-AUPRC")
ax.set_title("All 72 checkpoints", loc="left", color=INK)
ax.set_xticks([1e1, 1e4, 1e7, 1e10, 1e13])
panel(ax, "b")
ax = axs[2]
for _, r in p9.iterrows():
    br = r.original_val_macro_auprc < 0.20; c = ORANGE if br else BLUE
    ax.plot([0, 1], [r.original_val_macro_auprc, r.recal_val_macro_auprc], color=c, lw=1.0, alpha=0.85, zorder=2)
    ax.scatter([0, 1], [r.original_val_macro_auprc, r.recal_val_macro_auprc], s=14, color=c, edgecolor="white", linewidth=0.7, zorder=3)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Saved", "Re-estimated"]); ax.set_xlim(-0.25, 1.25); ax.set_ylim(0, 0.6)
ax.set_ylabel("Validation macro-AUPRC"); ax.set_title("BatchNorm re-estimation (ERM)", loc="left", color=INK)
ax.grid(axis="x", visible=False)
panel(ax, "c", x=-0.3)
fig.legend(handles=[Line2D([0], [0], color=BLUE, lw=1.4, marker="o", ms=4, mec="white", label="Selected checkpoint functional"),
                    Line2D([0], [0], color=ORANGE, lw=1.4, marker="o", ms=4, mec="white", label="Selected checkpoint non-functional (validation macro-AUPRC < 0.20)")],
           loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, handlelength=2.0, columnspacing=2.5)
save(fig, "Fig2_normalization_failure")

# ================================================================== Fig 3: reproducibility before/after
t3 = pd.read_csv(f"{RES}/T3_reproducibility_decomposition.csv")
fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 64 * MM), gridspec_kw=dict(wspace=0.32, width_ratios=[0.8, 1.2]))
ax = axs[0]
ys = np.arange(len(DXORD))[::-1]
for metric, off, mk in (("within_seed", 0.13, "o"), ("cross_seed", -0.13, "s")):
    for y, dx in zip(ys, DXORD):
        o = t3[(t3.version == "original") & (t3.dx == dx)][metric].iloc[0]
        r = t3[(t3.version == "recalibrated") & (t3.dx == dx)][metric].iloc[0]
        ax.plot([o, r], [y + off, y + off], color=AXIS, lw=1.0, zorder=1)
        ax.scatter([o], [y + off], s=18, marker=mk, color=ORANGE, edgecolor="white", linewidth=0.7, zorder=3)
        ax.scatter([r], [y + off], s=18, marker=mk, color=BLUE, edgecolor="white", linewidth=0.7, zorder=3)
ax.set_yticks(ys); ax.set_yticklabels(DXORD); ax.set_xlim(-0.2, 1.0); ax.axvline(0, color=AXIS, lw=0.6)
ax.set_xlabel("Median Spearman ρ of count-adjusted lead-set rankings")
ax.set_title("Ranking agreement (27 lead sets)", loc="left", color=INK)
hd = [Line2D([0], [0], ls="", marker="o", ms=5, mfc=ORANGE, mec="white", label="Original checkpoints"),
      Line2D([0], [0], ls="", marker="o", ms=5, mfc=BLUE, mec="white", label="After re-estimation"),
      Line2D([0], [0], ls="", marker="o", ms=5, mfc=MUTED, mec="white", label="Same source, different seeds"),
      Line2D([0], [0], ls="", marker="s", ms=5, mfc=MUTED, mec="white", label="Different sources, same seed")]
ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(-0.05, -0.2), ncol=2, handletextpad=0.2, columnspacing=0.8, fontsize=6.4)
ax.grid(axis="y", visible=False)
panel(ax, "a", x=-0.2)
ax = axs[1]
groups = [("Lead count", ["count"], BLUE), ("Lead identity within count", ["identity_within_count"], ORANGE),
          ("Source-related", ["source", "source_x_count", "source_x_identity"], AQUA),
          ("Seed-related", ["seed_offset", "seed_x_mask"], YELLOW)]
xs = []; labels = []
pos = 0
for dx in DXORD:
    for v in ("original", "recalibrated"):
        row = t3[(t3.version == v) & (t3.dx == dx)].iloc[0]
        bottom = 0
        for gname, cols, c in groups:
            val = sum(row[cc] for cc in cols)
            ax.bar(pos, val - 0.6, bottom=bottom + 0.3, width=0.7, color=c, edgecolor="none", zorder=2)
            bottom += val
        xs.append(pos); labels.append("O" if v == "original" else "R")
        pos += 0.85
    pos += 0.55
ax.set_xticks(xs); ax.set_xticklabels(labels)
for i, dx in enumerate(DXORD):
    ax.text((xs[2 * i] + xs[2 * i + 1]) / 2, -9, dx, ha="center", va="top", fontsize=7.5, color=INK)
ax.set_ylim(0, 100); ax.set_ylabel("Share of retention sum of squares (%)")
ax.set_title("Variance partition of AUPRC retention (O = original, R = re-estimated)", loc="left", color=INK)
ax.legend(handles=[Patch(fc=c, ec="none", label=g) for g, _, c in groups], loc="upper left", bbox_to_anchor=(0.0, -0.2),
          ncol=4, handlelength=1.0, handletextpad=0.4, columnspacing=1.0, fontsize=6.6)
ax.grid(axis="x", visible=False)
panel(ax, "b", x=-0.1)
save(fig, "Fig3_reproducibility")

# ================================================================== Fig 4: exhaustive count vs identity
ex = pd.read_csv(os.environ.get("EX_CSV", "/home/claude/ex/ex.csv"))
DX = {733534002: "CLBBB", 713427006: "CRBBB", 270492004: "IAVB", 426783006: "NSR", 284470004: "PAC"}
EXCL = {("NSR", "cpsc_extra"), ("CLBBB", "cpsc_extra")}
ex["dx"] = ex.class_code.map(DX); ex = ex[ex.dx.notna()]
ex = ex[[(d, f) not in EXCL for d, f in zip(ex.dx, ex.fold)]]
pooled = ex.groupby(["dx", "lead_names", "lead_count"], as_index=False).auprc.mean()
fig, axs = plt.subplots(1, 3, figsize=(190 * MM, 62 * MM), gridspec_kw=dict(wspace=0.36, width_ratios=[1, 1, 1.05]))
rng = np.random.default_rng(3)
for ax, dx, lead, lab in ((axs[0], "CRBBB", "V1", "a"), (axs[1], "IAVB", "II", "b")):
    d = pooled[pooled.dx == dx].copy(); d["has"] = d.lead_names.map(lambda s: lead in s.split(","))
    jit = rng.uniform(-0.22, 0.22, len(d))
    for has, c, nm in ((False, ORANGE, f"Without {lead}"), (True, BLUE, f"With {lead}")):
        m = d.has == has
        ax.scatter(d.lead_count[m] + jit[m.values] + (0.0), d.auprc[m], s=9, color=c, edgecolor="white", linewidth=0.4, alpha=0.95, label=nm, zorder=3)
    ax.set_xticks(range(1, 9)); ax.set_xlim(0.4, 8.6)
    ax.set_xlabel("Number of independent leads in subset"); ax.set_ylabel(f"{dx} AUPRC (mean over held-out sources)")
    ax.set_title(f"{dx}: all 255 subsets", loc="left", color=INK)
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    panel(ax, lab, x=-0.2)
ax = axs[2]
ys = np.arange(len(DXORD))[::-1]
for y, dx in zip(ys, DXORD):
    lo, hi_ = K[f"r2_{dx}_diff_ci"]; v = K[f"r2_{dx}_diff"]
    ax.plot([lo, hi_], [y, y], color=BLUE, lw=1.6, solid_capstyle="round", zorder=2)
    ax.scatter([v], [y], s=22, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    ax.text(0.97, y, f"{K[f'r2_{dx}_count']:.2f} → {K[f'r2_{dx}_leads']:.2f}", va="center", ha="right", fontsize=6.6, color=INK2)
ax.set_yticks(ys); ax.set_yticklabels(DXORD); ax.set_xlim(-0.05, 0.98); ax.axvline(0, color=AXIS, lw=0.7)
ax.set_xticks([0, 0.2, 0.4, 0.6]); ax.spines["bottom"].set_bounds(-0.05, 0.65)
ax.set_xlabel("Gain in R² (which leads − lead count), 95% CI")
ax.set_title("Which leads vs how many", loc="left", color=INK)
ax.grid(axis="y", visible=False)
panel(ax, "c", x=-0.2)
save(fig, "Fig4_count_vs_identity")

# ================================================================== Fig 5: Shapley heatmap + agreement
po = pd.read_csv(f"{RES}/T4_shapley_pooled.csv")
S = po.pivot(index="dx", columns="lead", values="share").loc[DXORD, B8] * 100
A = po.pivot(index="dx", columns="lead", values="shapley").loc[DXORD, B8]
fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 66 * MM), gridspec_kw=dict(wspace=0.42, width_ratios=[1.55, 0.62]))
ax = axs[0]
cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"])
vmax = 22
im = ax.imshow(S.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
ax.grid(False)
for i in range(S.shape[0]):
    top = int(np.argmax(S.values[i]))
    for j in range(S.shape[1]):
        v = S.values[i, j]
        col = "white" if v > 13.5 else INK
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color=col, fontweight="bold" if j == top else "normal")
    ax.add_patch(Rectangle((top - 0.44, i - 0.44), 0.88, 0.88, fill=False, ec=INK, lw=1.0))
ax.set_xticks(range(8)); ax.set_xticklabels(B8); ax.set_yticks(range(5)); ax.set_yticklabels(DXORD)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("Shapley share of AUPRC gain over prevalence (%)", loc="left", color=INK)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2)
cb.ax.set_title("%", fontsize=7, color=INK2, pad=3)
panel(ax, "a", x=-0.09, y=1.04)
ax = axs[1]
ys = np.arange(len(DXORD))[::-1]
for y, dx in zip(ys, DXORD):
    lo, hi_ = K[f"ex_{dx}_W_ci"]; v = K[f"ex_{dx}_W"]
    ax.plot([lo, hi_], [y, y], color=BLUE, lw=1.6, solid_capstyle="round", zorder=2)
    ax.scatter([v], [y], s=22, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    ax.text(1.04, y, f"{K[f'ex_{dx}_top']}  {K[f'ex_{dx}_n_top_match']}/{K[f'ex_{dx}_n_src']}", va="center", ha="left", fontsize=6.6, color=INK2, clip_on=False)
ax.set_yticks(ys); ax.set_yticklabels(DXORD); ax.set_xlim(0, 1.0)
ax.set_xlabel("Kendall's W across held-out sources, 95% CI")
ax.set_title("Cross-source agreement", loc="left", color=INK)
ax.text(1.04, ys[0] + 0.55, "Top lead,\nsources", va="bottom", ha="left", fontsize=6.2, color=MUTED, clip_on=False)
ax.grid(axis="y", visible=False)
panel(ax, "b", x=-0.32, y=1.04)
save(fig, "Fig5_shapley")

# ================================================================== Graphical abstract (true size 13 x 5 cm)
fig = plt.figure(figsize=(130 * MM, 50 * MM)); fig.patch.set_facecolor("white")
axL = fig.add_axes([0.015, 0.05, 0.27, 0.9]); axL.set_axis_off(); axL.set_xlim(0, 10); axL.set_ylim(0, 10)
axL.text(0, 9.7, "Exhaustive lead removal", fontsize=7.4, fontweight="bold", va="top")
for j, l in enumerate(["All 255 subsets of the 8", "independent leads (I, II, V1–V6)", "6 held-out sources, 87,663 ECGs",
                       "3 training seeds, exact Shapley", "values, patient-level CIs"]):
    axL.text(0, 8.2 - j * 1.12, l, fontsize=5.9, va="top", color=INK2)
axL.add_patch(Rectangle((0, 0.4), 9.8, 2.2, fc="#fdf0ea", ec="none"))
axL.text(0.25, 1.5, "Silent normalization failure in\n28/72 runs; repair confirmed\nby clean retraining", fontsize=5.5, va="center", color=INK2)
axM = fig.add_axes([0.37, 0.25, 0.25, 0.58])
ys = np.arange(5)[::-1]
for y, dx in zip(ys, DXORD):
    axM.plot([K[f"r2_{dx}_count"], K[f"r2_{dx}_leads"]], [y, y], color=AXIS, lw=1.0, zorder=1)
    axM.scatter([K[f"r2_{dx}_count"]], [y], s=14, color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3)
    axM.scatter([K[f"r2_{dx}_leads"]], [y], s=14, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
axM.set_yticks(ys); axM.set_yticklabels(DXORD, fontsize=5.8); axM.set_xlim(0.3, 0.9); axM.set_xticks([0.3, 0.5, 0.7, 0.9])
axM.tick_params(labelsize=5.6); axM.grid(axis="y", visible=False)
axM.set_xlabel("Variance in AUPRC explained (R²)", fontsize=5.8, labelpad=1.5)
axM.legend(handles=[Line2D([0], [0], ls="", marker="o", ms=3.6, mfc=ORANGE, mec="white", label="How many leads"),
                    Line2D([0], [0], ls="", marker="o", ms=3.6, mfc=BLUE, mec="white", label="Which leads")],
           loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2, fontsize=5.6, handletextpad=0.1, columnspacing=0.8)
axM.set_title("Which leads > how many", loc="left", fontsize=7.4, fontweight="bold", color=INK, pad=4)
axR = fig.add_axes([0.715, 0.25, 0.27, 0.58])
axR.imshow(S.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto"); axR.grid(False)
for i in range(5):
    top = int(np.argmax(S.values[i])); axR.add_patch(Rectangle((top - 0.42, i - 0.42), 0.84, 0.84, fill=False, ec=INK, lw=0.8))
axR.set_xticks(range(8)); axR.set_xticklabels(B8, fontsize=5.4); axR.set_yticks(range(5)); axR.set_yticklabels(DXORD, fontsize=5.8)
axR.tick_params(length=0); [sp.set_visible(False) for sp in axR.spines.values()]
axR.set_title("Criterion leads rank first", loc="left", fontsize=7.4, fontweight="bold", color=INK, pad=4)
axR.text(-0.5, 5.6, "Boxed: top lead (V1: bundle-branch blocks;\nII: IAVB; I and II near-tied: NSR, PAC)", fontsize=5.2, va="top", color=INK2)
fig.savefig(f"{FIG}/Graphical_abstract.png", dpi=520, facecolor="white")
fig.savefig(f"{FIG}/Graphical_abstract.pdf", facecolor="white")
from PIL import Image as _Im; _Im.open(f"{FIG}/Graphical_abstract.png").convert("RGB").save(f"{FIG}/Graphical_abstract.tif", compression="tiff_lzw", dpi=(520, 520))
plt.close(fig)

# ================================================================== Supplementary figures
# S1: validation histories, all 72 runs, by objective
fig, axs = plt.subplots(1, 4, figsize=(190 * MM, 58 * MM), sharey=True, gridspec_kw=dict(wspace=0.10))
names = {"erm": "ERM", "lead": "LeadDRO", "domain": "DomainDRO", "joint": "JointDRO"}
for ax, m in zip(axs, ["erm", "lead", "domain", "joint"]):
    for _, r in ck[ck.method == m].iterrows():
        h = hi[(hi.method == m) & (hi.fold == r.fold) & (hi.seed == r.seed)].sort_values("epoch")
        c = ORANGE if r.broken else BLUE
        ax.plot(h.epoch, h.val_macro_auprc, color=c, lw=0.9, alpha=0.85)
        ax.scatter([r.best_epoch], [r.selected_val], s=11, color=c, edgecolor="white", linewidth=0.6, zorder=3)
    nb = int(ck[ck.method == m].broken.sum())
    ax.set_title(f"{names[m]}\n{nb} of 18 non-functional", loc="left", color=INK, fontsize=7.5, linespacing=1.3)
    ax.set_xticks([1, 5, 10]); ax.set_xlabel("Epoch")
axs[0].set_ylabel("Validation macro-AUPRC")
handles = [Line2D([], [], color=BLUE, marker="o", markersize=3.5, markeredgecolor="white", label=f"Selected checkpoint functional ({int((~ck.broken).sum())})"),
           Line2D([], [], color=ORANGE, marker="o", markersize=3.5, markeredgecolor="white", label=f"Selected checkpoint non-functional ({int(ck.broken.sum())})")]
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=6.8, handlelength=1.6)
save(fig, "FigS1_validation_histories72")
# S2: per-source Shapley share heatmaps
sb = pd.read_csv(f"{RES}/S_shapley_by_source.csv")
FN = {"chapman_shaoxing": "Chapman–Shaoxing", "cpsc2018": "CPSC 2018", "cpsc_extra": "CPSC Extra", "georgia": "Georgia", "ningbo": "Ningbo", "ptbxl": "PTB-XL"}
fig, axs = plt.subplots(1, 5, figsize=(190 * MM, 48 * MM), gridspec_kw=dict(wspace=0.08))
for k_, (ax, dx) in enumerate(zip(axs, DXORD)):
    d = (sb[sb.dx == dx].pivot(index="fold", columns="lead", values="share")[B8] * 100).reindex(list(FN))
    ax.imshow(np.ma.masked_invalid(d.values), cmap=cmap, vmin=0, vmax=30, aspect="auto"); ax.grid(False)
    for i in range(d.shape[0]):
        if np.isnan(d.values[i]).all():
            ax.text(3.5, i, "excluded (<50 positives)", ha="center", va="center", fontsize=5.8, color=MUTED); continue
        top = int(np.nanargmax(d.values[i])); ax.add_patch(Rectangle((top - 0.44, i - 0.44), 0.88, 0.88, fill=False, ec=INK, lw=0.9))
    ax.set_xticks(range(8)); ax.set_xticklabels(B8, fontsize=6, rotation=90)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([FN[f] for f in d.index] if k_ == 0 else [], fontsize=6.3)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(dx, fontsize=7.5, color=INK)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 30)); sm.set_array([])
cb = fig.colorbar(sm, ax=list(axs), fraction=0.012, pad=0.01); cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=6, length=2); cb.ax.set_title("%", fontsize=6.5, color=INK2, pad=3)
save(fig, "FigS2_shapley_by_source")
print("figures written")
