"""Figure 2. Common-query gains and input controls from the saved partitions."""

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

from water_results import OUT, ROOT, VALIDATION as E

O = ROOT / "figures/water/Fig04"
O.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "axes.labelpad": 2,
        "legend.frameon": False,
        "legend.handletextpad": 0.3,
        "legend.columnspacing": 0.85,
        "legend.handlelength": 1.0,
        "legend.fontsize": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.labelcolor": "#1f3039",
        "text.color": "#1f3039",
        "xtick.color": "#1f3039",
        "ytick.color": "#1f3039",
    }
)
G = pd.read_csv(OUT / "matched_gains.csv")
if (
    G.duplicated(["holdout", "seed", "rule"]).any()
    or len(G) != 60
    or not G.groupby(["holdout", "rule"]).size().eq(10).all()
):
    raise ValueError("Expected ten matched partitions per holdout and rule")
A = pd.read_csv(E / "input_sensitivity.csv")
P = pd.read_csv(E / "profile_permutation_metrics.csv")
ink = "#233745"
blue = "#719dca"
purple = "#8c85be"
teal = "#4da79e"
coral = "#db816e"
gold = "#e8aa39"
fig, axes = plt.subplots(3, 2, figsize=(6.45, 7.48))
fig.subplots_adjust(left=0.102, right=0.985, bottom=0.067, top=0.946, hspace=0.61, wspace=0.34)


def leg(ax, n):
    ax.legend(
        ncols=n, loc="lower center", bbox_to_anchor=(0.51, 1.015), borderaxespad=0, borderpad=0.03
    )


def line(ax):
    ax.axhline(0, color=ink, lw=0.6, ls=":", zorder=0)


def points(ax, x, v, co, l, mark, dx=0.065):
    z = np.linspace(-dx, dx, len(v))
    ax.scatter(x + z, v, c=co, s=14, marker=mark, edgecolors=ink, lw=0.27, label=l, alpha=0.83)
    ax.hlines(np.median(v), x - dx * 1.6, x + dx * 1.6, lw=1.5, color=co, zorder=3)


for ax, k, yl in [
    (axes[0, 0], "gain_pp", "Contrast MAE gain (pp)"),
    (axes[2, 1], "loss_reduction_pp", "Loss reduction (pp)"),
]:
    for j, t in enumerate(["exact", "broad"]):
        for n, (s, co, mark) in enumerate(
            zip(["Point", "Contrast", "TOPSIS"], [blue, purple, teal], ["o", "s", "^"])
        ):
            v = G[(G.holdout == t) & (G.rule == s)][k].values
            points(ax, j + (n - 1) * 0.23, v, co, s if not j else None, mark)
    ax.set_xticks([0, 1], ["Operating\ncondition", "Context"])
    line(ax)
    leg(ax, 3)
    ax.set_ylabel(yl)
    ax.set_xlim(-0.48, 1.48)
names = ["Ridge", "RandomForest", "LightGBM"]


def pairs(ax, vals, label, colors):
    for j, (x, l) in enumerate(vals):
        q = x.groupby("method").value.agg(["min", "median", "max"]).reindex(names)
        v = q["median"]
        ax.errorbar(
            np.arange(3) + (j - 0.5) * 0.25,
            v,
            yerr=[v - q["min"], q["max"] - v],
            fmt=["o", "s"][j],
            color=colors[j],
            ms=4.2,
            capsize=2.2,
            lw=0.94,
            label=l,
        )
    ax.set_xticks(range(3), ["Ridge", "Random\nforest", "LightGBM"])
    ax.set_xlim(-0.47, 2.47)
    ax.set_ylabel(label)
    leg(ax, 2)


def values(v, metric="contrast_mae_pp"):
    return A[(A.track == "broad") & (A.variant == v)].set_index(["method", "seed"])[metric]


pairs(
    axes[0, 1],
    [
        (values(v).rename("value").reset_index(), l)
        for v, l in [("Descriptors", "Descriptors"), ("Material_ID", "Material ID")]
    ],
    "Contrast MAE (pp)",
    [blue, coral],
)
ax = axes[1, 0]
for j, t in enumerate(["exact", "broad"]):
    points(ax, j, P[P.track == t].contrast_mae_pp, blue, "Permuted" if not j else None, "o", 0.18)
    ref = A[
        (A.track == t) & (A.seed == 11) & (A.method == "LightGBM") & (A.variant == "Descriptors")
    ].contrast_mae_pp.iloc[0]
    ax.scatter(
        j,
        ref,
        color=coral,
        marker="*",
        s=65,
        edgecolors=ink,
        lw=0.45,
        zorder=5,
        label="Measured" if not j else None,
    )
ax.set_xticks([0, 1], ["Operating\ncondition", "Context"])
leg(ax, 2)
ax.set_ylabel("Contrast MAE (pp)")
pairs(
    axes[1, 1],
    [
        ((values("Descriptors") - values(v)).rename("value").reset_index(), l)
        for v, l in [("Source_time", "Time"), ("Source_time_concentration_dose", "Time + loading")]
    ],
    "Contrast MAE gain (pp)",
    [teal, purple],
)
line(axes[1, 1])
pairs(
    axes[2, 0],
    [
        (
            (values("Exclude_raw_r_gt1", k) - values("Descriptors", k))
            .rename("value")
            .reset_index(),
            l,
        )
        for k, l in [("point_mae_pp", "Point MAE"), ("contrast_mae_pp", "Contrast MAE")]
    ],
    "Error change (pp)",
    [blue, gold],
)
line(axes[2, 0])
for ax, l in zip(axes.flat, "abcdef"):
    ax.text(-0.229, 1.052, l, transform=ax.transAxes, fontsize=11)
fig.savefig(O / "Figure_4.png", dpi=720)
fig.savefig(
    O / "Figure_4.pdf",
    metadata={
        "Author": "CHONG LIU",
        "Creator": "CHONG LIU",
        "Title": "Validation and input controls",
    },
)
plt.close(fig)
