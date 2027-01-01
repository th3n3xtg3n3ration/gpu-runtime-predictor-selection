"""Draws the figures of the paper to results/figures as PDF and PNG, from the CSV files in results/."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scores import SIGN  # noqa: E402
from src.statistics import bootstrap_mean, grid  # noqa: E402
from src.study import HELIOS_JUNE, LOADS, RESULTS, read_csv  # noqa: E402

OUT = RESULTS / "figures"
NAME = {"MAE": "MAE", "RMSE": "RMSE", "logMAE": "Log-MAE", "MAPE": "MAPE", "Pearson": "Pearson", "Spearman": "Spearman",
        "Kendall": "Kendall", "SPT": "SPT score", "GPU-weighted": "GPU-weighted score"}
BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8a8a8a"
MM = 1 / 25.4
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=250)
    plt.close(fig)


# ---- figure: alignment and selection loss on the confirmation workloads ----
d = read_csv("confirmation_moderate.csv")
fig, ax = plt.subplots(1, 2, figsize=(174 * MM, 68 * MM), sharey=True)
order = list(SIGN)[::-1]
for a, k, lab in ((ax[0], "alignment", "Alignment with JCT reduction"), (ax[1], "selection_loss", "Selection loss (percentage points)")):
    for i, m in enumerate(order):
        w = grid(d, m, k)
        e, lo, hi = bootstrap_mean(w)
        col = BLUE if m == "GPU-weighted" else "#333333"
        a.scatter(w.ravel(), np.full(w.size, i) - 0.22, s=7, color=GREY, alpha=.6, lw=0, zorder=2)
        a.plot([lo, hi], [i + .12] * 2, color=col, lw=1.6, solid_capstyle="round", zorder=3)
        a.scatter([e], [i + .12], s=26, color=col, edgecolor="white", lw=.8, zorder=4)
    a.set_xlabel(lab)
    a.grid(axis="x", color="#e6e6e6", lw=.5)
    a.set_axisbelow(True)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
ax[0].axvline(0, color="#b5b5b5", lw=.8)
ax[0].set_yticks(range(len(order)), [NAME[m] for m in order])
for a, l in zip(ax, "ab"):
    a.set_title(l, loc="left", fontweight="bold", fontsize=9)
fig.tight_layout(w_pad=2)
save(fig, "fig_confirm")

# ---- figure: alignment against offered load, mean over the Helios clusters in June ----
A = read_csv("alignment_by_load.csv")
A = A[A.workload.isin(HELIOS_JUNE)].groupby(["metric", "load"]).alignment.mean()
fig, a = plt.subplots(figsize=(84 * MM, 62 * MM))
x = sorted(LOADS)
for m, col, mk in (("GPU-weighted", BLUE, "o"), ("RMSE", ORANGE, "s"), ("Spearman", GREEN, "^"), ("MAE", PINK, "D")):
    a.plot(x, [A[m, l] for l in x], color=col, marker=mk, ms=4.5, lw=1.4, mec="white", mew=.6, label=NAME[m])
a.axhline(0, color="#b5b5b5", lw=.8)
a.set_xscale("log", base=2)
a.set_xticks(x, [f"{l:g}" for l in x])
a.minorticks_off()
a.set_xlabel("Offered GPU load")
a.set_ylabel("Mean alignment")
a.grid(axis="y", color="#e6e6e6", lw=.5)
a.legend(ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0), handlelength=1.8, columnspacing=1.2)
fig.tight_layout()
save(fig, "fig_load")

# ---- figure: one workload as an illustration ----
W = "Uranus-06"
q = read_csv("metrics.csv").query("workload == @W").set_index("predictor")
g = read_csv("jct_reduction.csv").query("workload == @W").set_index("policy").jct_reduction
fig, ax = plt.subplots(1, 3, figsize=(174 * MM, 56 * MM), sharey=True)
trees = q.index.str.startswith(("rf", "xgb", "lgbm"))
for a, (m, lab), l in zip(ax, (("MAE", "MAE (h), lower is better"), ("Spearman", "Spearman's $\\rho$"), ("GPU-weighted", "GPU-weighted score")), "abc"):
    for f, col, mk, P in (("Tree ensembles", BLUE, "o", q.index[trees]), ("Neural networks", ORANGE, "^", q.index[~trees])):
        a.scatter(q.loc[P, m] / (3600 if m == "MAE" else 1), g[P], s=22, color=col, marker=mk, edgecolor="white", lw=.6, label=f, zorder=3)
    a.set_xlabel(lab)
    a.grid(color="#e6e6e6", lw=.5)
    a.set_axisbelow(True)
    a.set_title(l, loc="left", fontweight="bold", fontsize=9)
ax[0].set_ylabel("JCT reduction (%)")
ax[0].legend(loc="best", handletextpad=.3)
fig.tight_layout(w_pad=1.5)
save(fig, "fig_example")
