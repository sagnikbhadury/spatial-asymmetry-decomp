"""Generate the complete reviewer-revised manuscript figure set."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import seaborn as sns

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from analysis.run_revision_analyses import (
    OUT, DATA, load_legacy_pair_table, plot_benchmark, plot_crc_components,
    plot_simulation, save_metric_schematic,
)


def save_spatial_example() -> None:
    cells = pd.read_csv(DATA / "CRC_data_cleaned_corrected.csv")
    block = cells.loc[(cells.patient == 18) & (cells.img == "36_A")].copy()
    focus = {"B cells", "CD163+ macros", "CD68+ macros", "CD4+ T cells", "CD8+ T cells", "Tregs"}
    block["display_type"] = block.type.where(block.type.isin(focus), "Other annotated cells")
    types = sorted(block.display_type.dropna().unique())
    palette = dict(zip(types, sns.color_palette("colorblind", len(types))))
    fig, ax = plt.subplots(figsize=(7.1, 5.3), constrained_layout=True)
    for cell_type, d in block.groupby("display_type"):
        ax.scatter(d.X, d.Y, s=7, alpha=.72, color=palette[cell_type], label=cell_type)
    ax.set_title(f"CRC cell phenotypes (n={len(block):,})", loc="left", weight="bold")
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, .5), loc="center left", fontsize=8.5)
    fig.suptitle("Representative CRC image: patient 18, image 36_A", weight="bold", fontsize=12)
    fig.savefig(OUT / "figure_2a_crc_spatial_phenotypes.png", dpi=300)
    plt.close(fig)

    hist, xe, ye = np.histogram2d(block.X, block.Y, bins=120)
    smooth = gaussian_filter(hist.T, sigma=2)
    fig, ax = plt.subplots(figsize=(7.1, 5.3), constrained_layout=True)
    ax.imshow(smooth, origin="lower", aspect="equal",
              extent=[xe.min(), xe.max(), ye.min(), ye.max()], cmap="magma")
    ax.invert_yaxis(); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title("Smoothed all-cell density (descriptive)", loc="left", weight="bold")
    fig.suptitle("Representative CRC image: patient 18, image 36_A", weight="bold", fontsize=12)
    fig.savefig(OUT / "figure_2b_crc_spatial_density.png", dpi=300)
    plt.close(fig)


def save_raw_metrics() -> None:
    d = load_legacy_pair_table("crc")
    results = pd.read_csv(OUT / "crc_all_pairs_revised.csv")
    pairs = results.nsmallest(6, "total_q_by").cell_pair.tolist()
    d = d[d.cell_pair.isin(pairs)].copy()
    d["group"] = d.pathology.map({0: "CLR", 1: "DII"})
    long = d.melt(
        id_vars=["cell_pair", "group"],
        value_vars=["coverage_a_by_b", "coverage_b_by_a", "asymmetry_signed", "coverage_symmetric"],
        var_name="metric", value_name="percentage_points",
    )
    long["metric"] = long.metric.map({
        "coverage_a_by_b": "% A covered by B", "coverage_b_by_a": "% B covered by A",
        "asymmetry_signed": "signed difference", "coverage_symmetric": "symmetric coverage",
    })
    for part, subset in zip(("a", "b", "c"), (pairs[:2], pairs[2:4], pairs[4:])):
        fig, axes = plt.subplots(2, 1, figsize=(7.1, 7.2), sharey=True)
        for ax, pair in zip(axes, subset):
            block = long[long.cell_pair == pair]
            sns.boxplot(data=block, x="metric", y="percentage_points", hue="group", ax=ax,
                        palette={"CLR": "#3B82B4", "DII": "#D95F59"}, fliersize=1)
            n0 = d[(d.cell_pair == pair) & (d.pathology == 0)].shape[0]
            n1 = d[(d.cell_pair == pair) & (d.pathology == 1)].shape[0]
            ax.set_title(f"{pair}  |  images: CLR {n0}, DII {n1}", fontsize=10, loc="left")
            ax.tick_params(axis="x", labelrotation=12, labelsize=8.5)
            ax.set_xlabel(""); ax.set_ylabel("Percentage points")
            ax.legend_.remove()
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center",
                   bbox_to_anchor=(.5, .94), fontsize=9)
        fig.suptitle(f"CRC directional terms and symmetric coverage ({part.upper()})",
                     weight="bold", fontsize=12, y=.99)
        fig.subplots_adjust(left=.11, right=.98, bottom=.11, top=.84, hspace=.43)
        fig.savefig(OUT / f"figure_3{part}_crc_raw_directional_metrics.png", dpi=300)
        plt.close(fig)


def save_decomposition_schematic() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
    top = FancyBboxPatch((3.25, 3.65), 3.5, .9, boxstyle="round,pad=.08",
                         facecolor="#F4F4F4", edgecolor="#333", linewidth=1.4)
    left = FancyBboxPatch((.55, 1.35), 3.7, 1.15, boxstyle="round,pad=.08",
                          facecolor="#F8E7B5", edgecolor="#B87300", linewidth=1.4)
    right = FancyBboxPatch((5.75, 1.35), 3.7, 1.15, boxstyle="round,pad=.08",
                           facecolor="#DCEAF4", edgecolor="#33658A", linewidth=1.4)
    for box in (top, left, right):
        ax.add_patch(box)
    ax.text(5, 4.10, "Observed pathology contrast\n$c$", ha="center", va="center", fontsize=11)
    ax.text(2.4, 1.93, "Abundance-mediated\ncompositional pathway\n$\\alpha_A\\beta_A+\\alpha_B\\beta_B$",
            ha="center", va="center", fontsize=9.5, linespacing=1.05)
    ax.text(7.6, 1.93, "Organization-associated\npathway\n$c_{adj}$",
            ha="center", va="center", fontsize=9.5, linespacing=1.05)
    for x2 in (2.4, 7.6):
        ax.add_patch(FancyArrowPatch((5, 3.62), (x2, 2.55), arrowstyle="-|>",
                                    mutation_scale=15, lw=1.6, color="#444"))
    ax.text(5, 1.93, "+", ha="center", va="center", fontsize=19, weight="bold")
    ax.text(5, 4.95, "$c=(\\alpha_A\\beta_A+\\alpha_B\\beta_B)+c_{adj}$",
            ha="center", fontsize=13, weight="bold")
    ax.text(5, .45, "Mechanism-oriented mediation decomposition; causal interpretation is conditional on identification assumptions.",
            ha="center", fontsize=8.5, color="#8B1E1E")
    fig.savefig(OUT / "figure_4_decomposition_schematic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_component_forest() -> None:
    d = pd.read_csv(OUT / "crc_all_pairs_revised.csv").head(16).sort_values("total_effect")
    y = np.arange(len(d)); offset = .22
    halves = [("a", d.iloc[:8]), ("b", d.iloc[8:])]
    for part, block in halves:
        yy = np.arange(len(block))
        fig, ax = plt.subplots(figsize=(7.1, 5.9))
        ax.errorbar(block.total_effect, yy, xerr=1.96*block.total_se,
                    fmt="D", color="black", capsize=2, label="Total")
        ax.errorbar(block.abundance_component, yy+offset,
                    xerr=[block.abundance_component-block.abundance_ci_low,
                          block.abundance_ci_high-block.abundance_component],
                    fmt="o", color="#E99A12", capsize=2, label="Abundance-mediated")
        ax.errorbar(block.abundance_adjusted_residual, yy-offset,
                    xerr=[block.abundance_adjusted_residual-block.residual_ci_low,
                          block.residual_ci_high-block.abundance_adjusted_residual],
                    fmt="s", color="#33658A", capsize=2, label="Organization-associated")
        ax.axvline(0, color="black", lw=.8)
        ax.set_yticks(yy, block.cell_pair, fontsize=9)
        ax.set_xlabel("Effect estimate with nominal 95% interval")
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove() if ax.get_legend() is not None else None
        fig.suptitle(f"CRC component uncertainty ({part.upper()})", weight="bold", fontsize=11, y=.985)
        fig.legend(handles, labels, frameon=False, loc="upper center",
                   bbox_to_anchor=(.5, .94), ncol=2, fontsize=9)
        fig.text(.98, .025, "No component has BY q<0.05", ha="right",
                 color="#8B1E1E", fontsize=9)
        fig.subplots_adjust(left=.31, right=.98, bottom=.14, top=.82)
        fig.savefig(OUT / f"figure_7{part}_crc_component_forest.png", dpi=300)
        plt.close(fig)


def save_radius_sensitivity() -> None:
    d = pd.read_csv(OUT / "crc_radius_sensitivity_revised.csv")
    # Discovery counts exclude pairs whose outcome is identically zero at a radius
    # (zero standard error, p = 0), which run_mediator_paths/analysis found at 10 and
    # 20 um; q-values are recomputed over the remaining pairs (see
    # crc_radius_sensitivity_nondegenerate_q.csv).
    nd = pd.read_csv(OUT / "crc_radius_sensitivity_nondegenerate_q.csv")
    counts = nd.groupby("radius_um").agg(
        total=("total_q_by_nondegenerate", lambda x: (x < .05).sum()),
        abundance=("abundance_q_by_nondegenerate", lambda x: (x < .05).sum()),
        residual=("residual_q_by_nondegenerate", lambda x: (x < .05).sum()),
    ).reset_index()
    focus = d[d.cell_pair == "B cells × CD163+ macros"].sort_values("radius_um")
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 7.7))
    long = counts.melt("radius_um", var_name="family", value_name="discoveries")
    sns.lineplot(data=long, x="radius_um", y="discoveries", hue="family", marker="o", ax=axes[0],
                 palette={"total":"black","abundance":"#E99A12","residual":"#33658A"})
    axes[0].set_title("A  BY-adjusted discoveries", loc="left", weight="bold")
    axes[0].set_xlabel("Radius (µm)"); axes[0].set_ylabel("Number of pairs")
    axes[0].legend_.remove()
    for col, color, label in [
        ("total_effect", "black", "Total"), ("abundance_component", "#E99A12", "Abundance pathway"),
        ("abundance_adjusted_residual", "#33658A", "Organization pathway")]:
        axes[1].plot(focus.radius_um, focus[col], marker="o", color=color, label=label)
    axes[1].axhline(0, color="gray", lw=.8)
    axes[1].set_title("B  B cell × CD163+ macrophage", loc="left", weight="bold")
    axes[1].set_xlabel("Radius (µm)"); axes[1].set_ylabel("Asymmetry difference (points)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(.5, .94), fontsize=9)
    fig.suptitle("CRC radius sensitivity with dependence-robust inference",
                 weight="bold", fontsize=12, y=.99)
    fig.subplots_adjust(left=.12, right=.98, bottom=.09, top=.86, hspace=.42)
    fig.savefig(OUT / "figure_8_crc_radius_sensitivity.png", dpi=300)
    plt.close(fig)


def save_pancreatic_spatial_example() -> None:
    full = pd.read_csv(DATA / "PANC_cells_base_types.csv")
    block = full.loc[(full.patient == "PDAC_503") & (full.img == "503_B")].copy()
    palette = {
        "Epithelial": "#7A5195", "CD8 T cell": "#2F9E44",
        "CD4 T cell": "#2D7DD2", "CD163 macrophage": "#E76F51",
    }
    fig, ax = plt.subplots(figsize=(7.1, 5.5), constrained_layout=True)
    for cell_type, d in block.groupby("type"):
        ax.scatter(d.X, d.Y, s=7, alpha=.75, color=palette.get(cell_type, "#777777"),
                   label=f"{cell_type} (n={len(d):,})")
    ax.set_title(f"Representative PDAC image 503_B: cell phenotypes (n={len(block):,})",
                 loc="left", weight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=9, bbox_to_anchor=(1.02, .5), loc="center left")
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    fig.savefig(OUT / "figure_10a_pancreatic_spatial_phenotypes.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    hist, xe, ye = np.histogram2d(block.X, block.Y, bins=100)
    smooth = gaussian_filter(hist.T, sigma=2)
    fig, ax = plt.subplots(figsize=(7.1, 5.5), constrained_layout=True)
    ax.imshow(smooth, origin="lower", aspect="equal",
              extent=[xe.min(), xe.max(), ye.min(), ye.max()], cmap="magma")
    ax.invert_yaxis(); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title("Representative PDAC image 503_B: smoothed all-cell density",
                 loc="left", weight="bold", fontsize=11)
    fig.savefig(OUT / "figure_10b_pancreatic_spatial_density.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def save_pancreatic_results() -> None:
    pair = pd.read_csv(OUT / "pancreatic_corrected_pair_table.csv")
    use = pair.loc[pair.cell_pair == "CD4 T cell × CD8 T cell"].copy()
    use["group"] = use.pathology.map({0: "IPMN", 1: "PDAC"})
    long = use.melt(
        id_vars=["group"],
        value_vars=["coverage_a_by_b", "coverage_b_by_a", "asymmetry_signed", "coverage_symmetric"],
        var_name="metric", value_name="percentage_points",
    )
    long["metric"] = long.metric.map({
        "coverage_a_by_b": "CD4 covered\nby CD8",
        "coverage_b_by_a": "CD8 covered\nby CD4",
        "asymmetry_signed": "Signed\ndifference",
        "coverage_symmetric": "Symmetric\ncoverage",
    })
    fig, ax = plt.subplots(figsize=(7.1, 5.0))
    sns.boxplot(data=long, x="metric", y="percentage_points", hue="group", ax=ax,
                palette={"IPMN": "#3B82B4", "PDAC": "#D95F59"}, fliersize=1.5)
    handles, labels = ax.get_legend_handles_labels(); ax.legend_.remove()
    ax.set_xlabel(""); ax.set_ylabel("Percentage points")
    ax.set_title("CD4–CD8 directional terms", weight="bold", fontsize=11)
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(.5, .92), fontsize=9)
    fig.suptitle("Pancreatic raw spatial summaries", weight="bold", fontsize=12, y=.99)
    fig.subplots_adjust(left=.12, right=.98, bottom=.14, top=.80)
    fig.savefig(OUT / "figure_11_pancreatic_raw_directional_metrics.png", dpi=300)
    plt.close(fig)

    result = pd.read_csv(OUT / "pancreatic_corrected_decomposition.csv").iloc[0]
    estimates = np.array([result.total_effect, result.abundance_component,
                          result.abundance_adjusted_residual])
    lows = np.array([result.total_effect - 1.96 * result.total_se,
                     result.abundance_ci_low, result.residual_ci_low])
    highs = np.array([result.total_effect + 1.96 * result.total_se,
                      result.abundance_ci_high, result.residual_ci_high])
    qvals = [result.total_q_by, result.abundance_q_by, result.residual_q_by]
    labels = ["Total contrast", "Abundance-mediated", "Organization-associated"]
    colors = ["black", "#E99A12", "#33658A"]
    y = np.arange(3)
    fig, ax = plt.subplots(figsize=(7.1, 4.4))
    for i in range(3):
        ax.errorbar(estimates[i], y[i], xerr=[[estimates[i]-lows[i]], [highs[i]-estimates[i]]],
                    fmt=["D", "o", "s"][i], color=colors[i], capsize=3, markersize=7)
        ax.text(highs[i] + 1.2, y[i], f"q={qvals[i]:.3g}", va="center", fontsize=9)
    ax.axvline(0, color="gray", lw=.9)
    ax.set_yticks(y, labels); ax.invert_yaxis()
    ax.set_xlabel("PDAC minus IPMN difference in signed asymmetry (points)")
    ax.set_title("CD4–CD8 decomposition with nominal 95% intervals", weight="bold", fontsize=11)
    ax.margins(x=.12)
    fig.tight_layout()
    fig.savefig(OUT / "figure_12_pancreatic_supported_contrast.png", dpi=300)
    plt.close(fig)

    radius = pd.read_csv(OUT / "pancreatic_radius_sensitivity.csv").sort_values("radius_um")
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 7.2), sharex=True)
    specs = [
        ("total_effect", "total_q_by", "black", "Total"),
        ("abundance_component", "abundance_q_by", "#E99A12", "Abundance pathway"),
        ("abundance_adjusted_residual", "residual_q_by", "#33658A", "Organization pathway"),
    ]
    for effect, qvalue, color, label in specs:
        axes[0].plot(radius.radius_um, radius[effect], marker="o", color=color, label=label)
        axes[1].plot(radius.radius_um, radius[qvalue], marker="o", color=color, label=label)
    axes[0].axhline(0, color="gray", lw=.8)
    axes[0].set_ylabel("Asymmetry difference (points)")
    axes[0].set_title("A  Effect estimates", loc="left", weight="bold")
    axes[1].axhline(.05, color="#8B1E1E", ls="--", lw=1, label="q=0.05")
    axes[1].set_yscale("log"); axes[1].set_ylim(1e-6, 1)
    axes[1].set_ylabel("BY-adjusted q value (log scale)"); axes[1].set_xlabel("Radius (µm)")
    axes[1].set_title("B  Inferential sensitivity", loc="left", weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(.5, .94), fontsize=8.5)
    fig.suptitle("Pancreatic CD4–CD8 radius sensitivity", weight="bold", fontsize=12, y=.99)
    fig.subplots_adjust(left=.13, right=.98, bottom=.09, top=.86, hspace=.32)
    fig.savefig(OUT / "figure_13_pancreatic_radius_sensitivity.png", dpi=300)
    plt.close(fig)

    benchmark = pd.read_csv(OUT / "pancreatic_method_benchmark.csv")
    method_labels = {
        "giotto_log2_observed_expected": "Fixed-graph O/E",
        "squidpy_permutation_z": "Permutation z",
        "spicyr_aligned_count_adjusted": "Count-adjusted localization",
        "context_conditioned_log2_oe_proxy": "Context-conditioned O/E",
    }
    benchmark["label"] = benchmark.method.map(method_labels)
    benchmark["z"] = benchmark.effect / benchmark.se
    benchmark = benchmark.sort_values("z")
    fig, ax = plt.subplots(figsize=(7.1, 4.4))
    colors = np.where(benchmark.q_by < .05, "#2B8CBE", "#A6A6A6")
    ax.barh(benchmark.label, benchmark.z, color=colors)
    ax.axvline(0, color="black", lw=.8); ax.axvline(1.96, color="#8B1E1E", ls="--", lw=.9)
    ax.axvline(-1.96, color="#8B1E1E", ls="--", lw=.9)
    for y0, (_, row) in enumerate(benchmark.iterrows()):
        ax.text(row.z + (.12 if row.z >= 0 else -.12), y0, f"q={row.q_by:.3g}",
                va="center", ha="left" if row.z >= 0 else "right", fontsize=8.5)
    ax.set_xlabel("Cluster-robust standardized group contrast (estimate/SE)")
    ax.set_title("Pancreatic CD4–CD8 method comparison", weight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "figure_14_pancreatic_method_benchmark.png", dpi=300)
    plt.close(fig)

    support = pd.read_csv(OUT / "pancreatic_base_lineage_pair_support.csv").sort_values(
        "n_images_both_present"
    )
    y = np.arange(len(support)); height = .36
    fig, ax = plt.subplots(figsize=(7.1, 4.8))
    ax.barh(y-height/2, support.n_ipmn_both_present, height=height, color="#3B82B4", label="IPMN")
    ax.barh(y+height/2, support.n_pdac_both_present, height=height, color="#D95F59", label="PDAC")
    ax.axvline(10, color="black", ls="--", lw=1, label="Minimum per group")
    ax.set_yticks(y, support.cell_pair, fontsize=8.5)
    ax.set_xlabel("Images in which both lineages are present")
    ax.set_title("Pancreatic pairwise image support", weight="bold", fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(.5, .93), fontsize=8.5)
    fig.subplots_adjust(left=.34, right=.98, bottom=.13, top=.80)
    fig.savefig(OUT / "figure_15_pancreatic_pair_support.png", dpi=300)
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    save_metric_schematic()
    save_spatial_example()
    save_raw_metrics()
    save_decomposition_schematic()
    plot_simulation(pd.read_csv(OUT / "simulation_summary.csv", keep_default_na=False))
    plot_crc_components(pd.read_csv(OUT / "crc_all_pairs_revised.csv"))
    save_component_forest()
    save_radius_sensitivity()
    plot_benchmark(pd.read_csv(OUT / "crc_method_benchmark.csv"))
    save_pancreatic_spatial_example()
    save_pancreatic_results()
    print("Complete revised figure set written to", OUT)


if __name__ == "__main__":
    main()
