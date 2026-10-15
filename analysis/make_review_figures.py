"""Reduced review figure set for the asymmetry manuscript.

Writes five PNGs (6.3 in wide, 300 dpi) to revision_outputs/review_figures/.
Nothing else in the project is modified.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision_outputs" / "review_figures"
OUT.mkdir(parents=True, exist_ok=True)

CRC_PAIRS_30 = ROOT / "legacy_results" / "CRC_sensitivity_analysis" / "threshold_30um" / "decomposition_data.csv"
PANC_PAIRS = ROOT / "revision_outputs" / "pancreatic_corrected_pair_table.csv"
CRC_RESULTS = ROOT / "revision_outputs" / "crc_all_pairs_revised.csv"
CRC_RADIUS = ROOT / "revision_outputs" / "crc_radius_sensitivity_revised.csv"
PANC_RADIUS = ROOT / "revision_outputs" / "pancreatic_radius_sensitivity.csv"
CRC_CELLS = ROOT / "data" / "CRC_data_cleaned_corrected.csv"
PANC_CELLS = ROOT / "data" / "PANC_cells_base_types.csv"

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "hatch.linewidth": 0.6,
})

FIG_W = 6.3
EN = "–"
MU = "µm"

# pathway palette
TOTAL = dict(color="black", marker="D", label="total contrast")
ABUND = dict(color="#E69F00", marker="o", label="abundance-mediated pathway (plug-in)")
ORGAN = dict(color="#0072B2", marker="s", label="organization-associated pathway")

GROUP0 = dict(facecolor="white", edgecolor="black", hatch="//")
GROUP1 = dict(facecolor="#4D4D4D", edgecolor="black")
ZERO = dict(color="grey", linestyle="--", linewidth=0.8, zorder=0)

# spatial palette
SPATIAL_CRC = {
    "B cells": ("#D55E00", "o", "B cells"),
    "CD163+ macros": ("#0072B2", "^", "CD163+ macrophages"),
    "CD4+ T cells": ("#009E73", "s", "CD4+ T cells"),
    "CD8+ T cells": ("#CC79A7", "D", "CD8+ T cells"),
    "CD68+ macros": ("#E69F00", "p", "CD68+ macrophages"),
    "Tregs": ("#56B4E9", "*", "regulatory T cells"),
}
OTHER_GREY = "#D9D9D9"

# manuscript names for the per-pair tables
NAME_MAP = {
    "CD163+ macros": "CD163+ macrophages",
    "CD68+ macros": "CD68+ macrophages",
    "Tregs": "regulatory T cells",
    "memory CD4+ T": "memory CD4+ T cells",
    "generic immune": "generic immune cells",
    "CD4 T cell": "CD4 T cells",
    "CD8 T cell": "CD8 T cells",
    "CD163 macrophage": "CD163+ macrophages",
    "Epithelial": "epithelial cells",
}


def nice(name: str) -> str:
    return NAME_MAP.get(name, name)


def singular(name: str) -> str:
    name = nice(name)
    return name[:-1] if name.endswith("s") else name


def split_pair(pair: str) -> tuple[str, str]:
    a, b = pair.split(" × ")
    return a, b


def pair_label(pair: str) -> str:
    a, b = split_pair(pair)
    return f"{nice(a)}{EN}{nice(b)}"


def panel_letter(ax, letter, dx=-0.16, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            ha="left", va="bottom")


def fig_letter(fig, ax, letter, x_fig, dy=0.005):
    """Bold panel letter at figure x position x_fig, level with the top of ax."""
    pos = ax.get_position()
    fig.text(x_fig, pos.y1 + dy, letter, fontsize=11, fontweight="bold", ha="left", va="bottom")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_crc_pairs() -> pd.DataFrame:
    d = pd.read_csv(CRC_PAIRS_30)
    levels = sorted(d["pathology"].unique())
    d["group"] = d["pathology"].map({levels[0]: 0, levels[1]: 1})
    # harmonize() convention from run_radius_sensitivity_revised.py
    d["coverage_a_by_b"] = d["b_to_a_pct"]
    d["coverage_b_by_a"] = d["a_to_b_pct"]
    d["asymmetry_signed"] = d["coverage_b_by_a"] - d["coverage_a_by_b"]
    d["coverage_symmetric"] = (d["coverage_a_by_b"] + d["coverage_b_by_a"]) / 2
    return d


def load_panc_pairs() -> pd.DataFrame:
    d = pd.read_csv(PANC_PAIRS)
    d["group"] = d["pathology"].astype(int)
    return d


# ----------------------------------------------------------------------------
# Figure 1: spatial fields
# ----------------------------------------------------------------------------
def draw_scale_bar(ax, xmax, ymax, length=30.0):
    xr = ax.get_xlim()
    yr = ax.get_ylim()
    xspan = abs(xr[1] - xr[0])
    yspan = abs(yr[1] - yr[0])
    x1 = xmax - 0.03 * xspan
    x0 = x1 - length
    y = ymax - 0.04 * yspan
    ax.plot([x0, x1], [y, y], color="black", linewidth=2.5, solid_capstyle="butt", zorder=10)
    ax.text((x0 + x1) / 2, y - 0.015 * yspan, f"{int(length)} {MU}", ha="center", va="bottom",
            fontsize=8, zorder=10,
            bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none", alpha=0.8))


def finish_field(ax, cells):
    xmin, xmax = cells["X"].min(), cells["X"].max()
    ymin, ymax = cells["Y"].min(), cells["Y"].max()
    px = 0.02 * (xmax - xmin)
    py = 0.02 * (ymax - ymin)
    ax.set_xlim(xmin - px, xmax + px)
    ax.set_ylim(ymax + py, ymin - py)  # image convention: y increases downward
    ax.set_aspect("equal")
    ax.set_xlabel(f"x ({MU})")
    ax.set_ylabel(f"y ({MU})")
    ax.grid(False)
    draw_scale_bar(ax, xmax, ymax)


def fig_spatial_fields():
    crc = pd.read_csv(CRC_CELLS)
    crc_field = crc[(crc["patient"] == 18) & (crc["img"] == "36_A")].copy()
    panc = pd.read_csv(PANC_CELLS)
    panc_field = panc[(panc["patient"] == "PDAC_503") & (panc["img"] == "503_B")].copy()

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.4))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.94, bottom=0.36, wspace=0.3)

    # --- A: CRC field ---------------------------------------------------------
    ax = axes[0]
    handles = []
    counts = {}
    other = crc_field[~crc_field["type"].isin(SPATIAL_CRC)]
    ax.scatter(other["X"], other["Y"], s=3, c=OTHER_GREY, marker=".", linewidths=0, zorder=1,
               rasterized=True)
    for t, (col, mk, lab) in SPATIAL_CRC.items():
        sub = crc_field[crc_field["type"] == t]
        counts[lab] = len(sub)
        ax.scatter(sub["X"], sub["Y"], s=9, c=col, marker=mk, linewidths=0, zorder=2)
        handles.append(Line2D([], [], linestyle="none", marker=mk, color=col,
                              markersize=5, label=f"{lab} (n = {len(sub)})"))
    handles.append(Line2D([], [], linestyle="none", marker=".", color=OTHER_GREY,
                          markersize=6, label=f"all other cells (n = {len(other)})"))
    finish_field(ax, crc_field)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.2, -0.2), ncol=2,
              handletextpad=0.3, columnspacing=0.8, labelspacing=0.3, handlelength=1.0,
              borderaxespad=0)
    fig_letter(fig, ax, "A", 0.005)
    counts_crc = dict(counts, **{"all other cells": len(other)})

    # --- B: pancreatic field ---------------------------------------------------
    ax = axes[1]
    handles = []
    counts = {}
    epi = panc_field[panc_field["type"] == "Epithelial"]
    ax.scatter(epi["X"], epi["Y"], s=3, c=OTHER_GREY, marker=".", linewidths=0, zorder=1)
    mac = panc_field[panc_field["type"] == "CD163 macrophage"]
    ax.scatter(mac["X"], mac["Y"], s=5, c="#0072B2", marker="^", linewidths=0, zorder=2)
    cd4 = panc_field[panc_field["type"] == "CD4 T cell"]
    cd8 = panc_field[panc_field["type"] == "CD8 T cell"]
    ax.scatter(cd4["X"], cd4["Y"], s=14, c="#009E73", marker="s", linewidths=0, zorder=3)
    ax.scatter(cd8["X"], cd8["Y"], s=14, c="#CC79A7", marker="D", linewidths=0, zorder=4)
    handles = [
        Line2D([], [], linestyle="none", marker="s", color="#009E73", markersize=5,
               label=f"CD4 T cells (n = {len(cd4)})"),
        Line2D([], [], linestyle="none", marker="D", color="#CC79A7", markersize=5,
               label=f"CD8 T cells (n = {len(cd8)})"),
        Line2D([], [], linestyle="none", marker="^", color="#0072B2", markersize=4,
               label=f"CD163+ macrophages (n = {len(mac)})"),
    ]
    if len(epi):
        handles.append(Line2D([], [], linestyle="none", marker=".", color=OTHER_GREY,
                              markersize=6, label=f"epithelial cells (n = {len(epi)})"))
    counts = {"CD4 T cells": len(cd4), "CD8 T cells": len(cd8),
              "CD163+ macrophages": len(mac), "epithelial cells": len(epi)}
    finish_field(ax, panc_field)
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, -0.2), ncol=1,
              handletextpad=0.3, columnspacing=0.8, labelspacing=0.3, handlelength=1.0,
              borderaxespad=0)
    fig_letter(fig, ax, "B", ax.get_position().x0 - 0.1)

    fig.savefig(OUT / "fig_spatial_fields.png")
    plt.close(fig)
    return counts_crc, counts


# ----------------------------------------------------------------------------
# Box plot helper (figures 2 and 3)
# ----------------------------------------------------------------------------
def grouped_boxes(ax, df, cols, cat_labels, wrap=26):
    """Horizontal box plots: one y category per column of cols, two groups per category."""
    positions0, positions1 = [], []
    data0, data1 = [], []
    for i, c in enumerate(cols):
        data0.append(df.loc[df["group"] == 0, c].dropna().values)
        data1.append(df.loc[df["group"] == 1, c].dropna().values)
        positions0.append(i - 0.2)
        positions1.append(i + 0.2)
    common = dict(widths=0.32, whis=1.5, patch_artist=True, showfliers=True, orientation="horizontal",
                  whiskerprops=dict(color="black", linewidth=0.8),
                  capprops=dict(color="black", linewidth=0.8))
    ax.boxplot(data0, positions=positions0,
               boxprops=dict(facecolor=GROUP0["facecolor"], edgecolor="black",
                             hatch=GROUP0["hatch"], linewidth=0.8),
               medianprops=dict(color="black", linewidth=1.2),
               flierprops=dict(marker=".", markersize=3, markerfacecolor="black",
                               markeredgecolor="none", alpha=0.8),
               **common)
    ax.boxplot(data1, positions=positions1,
               boxprops=dict(facecolor=GROUP1["facecolor"], edgecolor="black", linewidth=0.8),
               medianprops=dict(color="white", linewidth=1.2),
               flierprops=dict(marker=".", markersize=3, markerfacecolor="#4D4D4D",
                               markeredgecolor="none", alpha=0.9),
               **common)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(["\n".join(textwrap.wrap(l, wrap)) for l in cat_labels], fontsize=8)
    ax.set_ylim(len(cols) - 0.45, -0.55)  # first category at the top
    ax.axvline(0, **ZERO)
    ax.set_xlabel("percentage points")
    allv = np.concatenate(data0 + data1)
    lo, hi = np.nanmin(allv), np.nanmax(allv)
    rng = hi - lo
    ax.set_xlim(lo - 0.04 * rng, hi + 0.04 * rng)
    ax.tick_params(axis="y", length=0)
    for i in range(0, len(cols), 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#F2F2F2", zorder=0, linewidth=0)


def group_handles(label0, label1):
    return [Patch(facecolor=GROUP0["facecolor"], edgecolor="black", hatch=GROUP0["hatch"],
                  label=label0),
            Patch(facecolor=GROUP1["facecolor"], edgecolor="black", label=label1)]


def cat_labels_for(a_name, b_name, radius=30, short=False):
    nb = "\u00a0"
    labs = [f"% {a_name} with a {singular(b_name)} within {radius}{nb}{MU}",
            f"% {b_name} with a {singular(a_name)} within {radius}{nb}{MU}",
            "signed asymmetry (second minus first)",
            "symmetric coverage (mean)"]
    if short:
        labs[2] = "signed asymmetry"
        labs[3] = "symmetric coverage"
    return labs


COLS = ["coverage_a_by_b", "coverage_b_by_a", "asymmetry_signed", "coverage_symmetric"]


# ----------------------------------------------------------------------------
# Figure 2: raw terms (main)
# ----------------------------------------------------------------------------
def fig_raw_terms_main():
    crc = load_crc_pairs()
    bc = crc[crc["cell_pair"] == "B cells × CD163+ macros"]
    panc = load_panc_pairs()
    cd = panc[panc["cell_pair"] == "CD4 T cell × CD8 T cell"]

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.4))
    fig.subplots_adjust(left=0.30, right=0.985, top=0.95, bottom=0.30, wspace=1.25)

    ax = axes[0]
    grouped_boxes(ax, bc, COLS, cat_labels_for("B cells", "CD163+ macrophages"), wrap=20)
    n0 = int((bc["group"] == 0).sum())
    n1 = int((bc["group"] == 1).sum())
    h_crc = group_handles(f"CLR (n = {n0} images)", f"DII (n = {n1} images)")
    fig_letter(fig, ax, "A", 0.005)

    ax = axes[1]
    grouped_boxes(ax, cd, COLS, cat_labels_for("CD4 T cells", "CD8 T cells", short=True), wrap=20)
    n0 = int((cd["group"] == 0).sum())
    n1 = int((cd["group"] == 1).sum())
    h_panc = group_handles(f"IPMN (n = {n0} images)", f"PDAC (n = {n1} images)")
    fig_letter(fig, ax, "B", ax.get_position().x0 - 0.27)
    fig.legend(handles=list(h_crc) + list(h_panc), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.005), handlelength=1.2, columnspacing=1.0, fontsize=8)

    fig.savefig(OUT / "fig_raw_terms_main.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure 3: raw terms (appendix, six smallest total_q_by)
# ----------------------------------------------------------------------------
def fig_raw_terms_appendix():
    res = pd.read_csv(CRC_RESULTS)
    top6 = res.sort_values(["total_q_by", "total_p"]).head(6)
    crc = load_crc_pairs()

    fig, axes = plt.subplots(3, 2, figsize=(FIG_W, 8.0))
    fig.subplots_adjust(left=0.30, right=0.985, top=0.95, bottom=0.08, wspace=1.25, hspace=0.75)
    letters = "ABCDEF"
    used = []
    for k, (ax, (_, row)) in enumerate(zip(axes.ravel(), top6.iterrows())):
        pair = row["cell_pair"]
        a, b = split_pair(pair)
        sub = crc[crc["cell_pair"] == pair]
        n0 = int((sub["group"] == 0).sum())
        n1 = int((sub["group"] == 1).sum())
        grouped_boxes(ax, sub, COLS, cat_labels_for(nice(a), nice(b)), wrap=20)
        x_left = 0.005 if k % 2 == 0 else ax.get_position().x0 - 0.27
        fig_letter(fig, ax, letters[k], x_left)
        pos = ax.get_position()
        fig.text(x_left + 0.035, pos.y1 + 0.006,
                 f"{pair_label(pair)}\n(CLR {n0}, DII {n1} images)", fontsize=8, ha="left",
                 va="bottom", linespacing=1.1)
        used.append((pair, n0, n1, row["total_q_by"]))
    fig.legend(handles=group_handles("CLR", "DII"), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.005), handlelength=1.2, columnspacing=1.5)
    fig.savefig(OUT / "fig_raw_terms_appendix.png")
    plt.close(fig)
    return used


# ----------------------------------------------------------------------------
# Figure 4: CRC forest
# ----------------------------------------------------------------------------
def fig_crc_forest():
    res = pd.read_csv(CRC_RESULTS)
    res["abs_total"] = res["total_effect"].abs()
    sel = res.sort_values("abs_total", ascending=False).head(16)
    sel = sel.sort_values("total_effect").reset_index(drop=True)  # most negative first (top)
    n = len(sel)

    fig, ax = plt.subplots(figsize=(FIG_W, 6.0))
    fig.subplots_adjust(left=0.36, right=0.87, top=0.945, bottom=0.17)

    y = np.arange(n)
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#F2F2F2", zorder=0, linewidth=0)

    tot = sel["total_effect"].values
    tot_se = sel["total_se"].values
    ab = (sel["abundance_component_a"] + sel["abundance_component_b"]).values
    ab_lo = sel["abundance_ci_low"].values
    ab_hi = sel["abundance_ci_high"].values
    org = sel["abundance_adjusted_residual"].values
    # Wald intervals with a t_{G-1} reference (G = patients) for the total and the organization pathway
    from scipy.stats import t as student_t
    tcrit = student_t.ppf(0.975, sel["n_patients"].values - 1)
    org_lo = org - tcrit * sel["residual_se"].values
    org_hi = org + tcrit * sel["residual_se"].values

    def err(center, lo, hi):
        return np.vstack([np.clip(center - lo, 0, None), np.clip(hi - center, 0, None)])

    ms = 4.5
    ax.errorbar(tot, y - 0.26, xerr=tcrit * tot_se, fmt=TOTAL["marker"], color=TOTAL["color"],
                markersize=ms, capsize=1.5, linewidth=0.9, zorder=3)
    ax.errorbar(ab, y, xerr=err(ab, ab_lo, ab_hi), fmt=ABUND["marker"], color=ABUND["color"],
                markersize=ms, capsize=1.5, linewidth=0.9, zorder=3)
    ax.errorbar(org, y + 0.26, xerr=err(org, org_lo, org_hi), fmt=ORGAN["marker"],
                color=ORGAN["color"], markersize=ms, capsize=1.5, linewidth=0.9, zorder=3)
    ax.axvline(0, **ZERO)

    labels = []
    for p, q in zip(sel["cell_pair"], sel["total_q_by"]):
        lab = pair_label(p)
        if len(lab) > 30:
            lab = lab.replace(EN, EN + "\n")
        labels.append(lab)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

    # right-hand column: image counts
    tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for yi, (g0, g1) in enumerate(zip(sel["n_group_0"], sel["n_group_1"])):
        ax.text(1.03, yi, f"{int(g0)} / {int(g1)}", transform=tr, fontsize=8, va="center",
                ha="left")
    ax.text(1.03, 1.0, "images\nCLR / DII", transform=ax.transAxes, fontsize=8, va="bottom",
            ha="left", linespacing=1.1)

    ax.set_xlabel("DII minus CLR difference in signed asymmetry (percentage points);\n"
                  "bars: 95% intervals (total and organization: cluster-robust t;\n"
                  "abundance: 999 patient-bootstrap resamples)", linespacing=1.15)
    handles = [
        Line2D([], [], linestyle="none", marker=TOTAL["marker"], color=TOTAL["color"],
               markersize=5, label="total contrast"),
        Line2D([], [], linestyle="none", marker=ABUND["marker"], color=ABUND["color"],
               markersize=5, label="abundance-mediated pathway (plug-in)"),
        Line2D([], [], linestyle="none", marker=ORGAN["marker"], color=ORGAN["color"],
               markersize=5, label="organization-associated pathway"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005),
               handletextpad=0.4, columnspacing=1.2)
    fig.savefig(OUT / "fig_crc_forest.png")
    plt.close(fig)
    return list(zip(sel["cell_pair"], sel["total_effect"], sel["total_q_by"]))


# ----------------------------------------------------------------------------
# Figure 5: radius sensitivity
# ----------------------------------------------------------------------------
def radius_panel(ax, df):
    df = df.sort_values("radius_um")
    r = df["radius_um"].values.astype(float)
    tot = df["total_effect"].values
    se = df["total_se"].values
    ab = (df["abundance_component_a"] + df["abundance_component_b"]).values
    org = df["abundance_adjusted_residual"].values

    def err(center, lo, hi):
        return np.vstack([np.clip(center - lo, 0, None), np.clip(hi - center, 0, None)])

    ms = 4.5
    from scipy.stats import t as student_t
    tcrit = student_t.ppf(0.975, df["n_patients"].values - 1)
    ax.errorbar(r - 1.5, tot, yerr=tcrit * se, fmt=TOTAL["marker"], color=TOTAL["color"],
                markersize=ms, capsize=1.5, linewidth=0.9, zorder=3)
    ax.errorbar(r, ab, yerr=err(ab, df["abundance_ci_low"].values, df["abundance_ci_high"].values),
                fmt=ABUND["marker"], color=ABUND["color"], markersize=ms, capsize=1.5,
                linewidth=0.9, zorder=3)
    ax.errorbar(r + 1.5, org, yerr=tcrit * df["residual_se"].values,
                fmt=ORGAN["marker"], color=ORGAN["color"], markersize=ms, capsize=1.5,
                linewidth=0.9, zorder=3)
    ax.axhline(0, **ZERO)
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.set_xlim(5, 55)
    ax.set_xlabel(f"radius ({MU})")
    ax.set_ylabel("difference in signed\nasymmetry (points)")


def fig_radius():
    crc = pd.read_csv(CRC_RADIUS)
    bc = crc[crc["cell_pair"] == "B cells × CD163+ macros"]
    panc = pd.read_csv(PANC_RADIUS)
    cd = panc[panc["cell_pair"] == "CD4 T cell × CD8 T cell"]

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.0))
    fig.subplots_adjust(left=0.125, right=0.99, top=0.86, bottom=0.37, wspace=0.42)

    ax = axes[0]
    radius_panel(ax, bc)
    ax.set_title(f"CRC, B cells{EN}CD163+ macrophages\n(DII minus CLR)", loc="left", fontsize=9,
                 pad=4)
    ax.set_ylim(-46, 6)
    ax.text(6.5, -44.5, f"at 10 {MU} both coverages are\nnear zero (medians 0%)", fontsize=8,
            ha="left", va="bottom", linespacing=1.1)
    fig_letter(fig, ax, "A", 0.005, dy=0.0)

    ax = axes[1]
    radius_panel(ax, cd)
    ax.set_title(f"pancreatic, CD4 T cells{EN}CD8 T cells\n(PDAC minus IPMN)", loc="left",
                 fontsize=9, pad=4)
    fig_letter(fig, ax, "B", ax.get_position().x0 - 0.12, dy=0.0)

    handles = [
        Line2D([], [], linestyle="none", marker=TOTAL["marker"], color=TOTAL["color"],
               markersize=5, label="total contrast"),
        Line2D([], [], linestyle="none", marker=ABUND["marker"], color=ABUND["color"],
               markersize=5, label="abundance-mediated pathway (plug-in)"),
        Line2D([], [], linestyle="none", marker=ORGAN["marker"], color=ORGAN["color"],
               markersize=5, label="organization-associated pathway"),
    ]
    leg = fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
                     handletextpad=0.4, columnspacing=1.0,
                     title="bars: 95% intervals (total: cluster-robust; "
                           "pathways: 999 patient-bootstrap resamples)")
    leg.get_title().set_fontsize(8)
    fig.savefig(OUT / "fig_radius.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    counts_crc, counts_panc = fig_spatial_fields()
    print("spatial CRC counts:", counts_crc)
    print("spatial pancreatic counts:", counts_panc)
    fig_raw_terms_main()
    used = fig_raw_terms_appendix()
    print("appendix pairs:")
    for p, n0, n1, q in used:
        print(f"  {pair_label(p)}  CLR {n0} / DII {n1}  q = {q:.3f}")
    forest = fig_crc_forest()
    print("forest pairs (top to bottom):")
    for p, t, q in forest:
        print(f"  {pair_label(p)}  total = {t:+.2f}  q = {q:.3f}")
    fig_radius()
    print("written to", OUT)
