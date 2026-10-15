"""Run all reviewer-requested analyses and create manuscript-ready outputs."""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from asymmetry_decomp.benchmark import benchmark_dataset
from asymmetry_decomp.core import decompose_pair_table
from asymmetry_decomp.simulation import SCENARIOS, run_simulation_study

# The saved 2026-08-11 tables were produced with a normal Wald reference and the bootstrap-mean
# abundance estimate, with degenerate (zero-variance) pairs kept in the q-value families.  The
# package defaults are now the manuscript's primary inference (t_{G-1}, plug-in, degenerate pairs
# excluded), so the options are passed explicitly here to keep these outputs reproducible.
LEGACY_INFERENCE = dict(reference="normal", abundance_estimate="bootstrap_mean", exclude_degenerate=False)

OUT = PROJECT / "revision_outputs"
DATA = PROJECT / "data"
LEGACY = PROJECT / "legacy_results"
OUT.mkdir(exist_ok=True)


def load_legacy_pair_table(dataset: str) -> pd.DataFrame:
    # The 30-unit CRC pair table of the submitted analysis (identical to the former
    # "mediation_results_CRC 30mum/decomposition_data.csv").  The pancreatic legacy table is not
    # distributed; the pancreatic analyses use the corrected table from preprocess_pancreatic.py.
    if dataset != "crc":
        raise ValueError("only the CRC legacy pair table is distributed")
    d = pd.read_csv(LEGACY / "CRC_sensitivity_analysis" / "threshold_30um" / "decomposition_data.csv")
    # Harmonize the submitted names with the documented directional definition.
    d["coverage_a_by_b"] = d["b_to_a_pct"]
    d["coverage_b_by_a"] = d["a_to_b_pct"]
    d["coverage_symmetric"] = 0.5 * (d["a_to_b_pct"] + d["b_to_a_pct"])
    return d


def save_metric_schematic() -> None:
    rng = np.random.default_rng(4)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.7), constrained_layout=True)
    # Both patterns have signed asymmetry near zero, but radically different mixing.
    a1 = rng.uniform([20, 20], [210, 380], size=(45, 2))
    b1 = rng.uniform([290, 20], [480, 380], size=(45, 2))
    a2 = rng.uniform([20, 20], [480, 380], size=(45, 2))
    b2 = np.clip(a2 + rng.normal(0, 8, size=a2.shape), [20, 20], [480, 380])
    for ax, a, b, title, subtitle in [
        (axes[0], a1, b1, "Segregation", "both directional coverages low"),
        (axes[1], a2, b2, "Symmetric mixing", "both directional coverages high"),
    ]:
        ax.scatter(a[:, 0], a[:, 1], s=22, label="A", color="#20639B")
        ax.scatter(b[:, 0], b[:, 1], s=22, label="B", color="#ED553B", marker="^")
        ax.set_title(f"{title}\n{subtitle}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(0, 500); ax.set_ylim(0, 400)
    axes[0].legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    fig.suptitle("Signed asymmetry alone cannot distinguish these limiting cases", weight="bold", fontsize=11)
    fig.savefig(OUT / "figure_1_metric_definition.png", dpi=300)
    plt.close(fig)


def plot_simulation(summary: pd.DataFrame) -> None:
    labels = {
        "null": "Null", "composition_only": "Composition\nonly",
        "directional_architecture": "Directional\norganization",
        "symmetric_colocalization": "Symmetric\nco-localization", "mixed": "Mixed",
    }
    plot = summary.copy()
    plot["scenario"] = plot["scenario"].map(labels)
    plot["outcome"] = plot["outcome"].map({
        "asymmetry_signed": "Signed asymmetry", "coverage_symmetric": "Symmetric coverage"
    })
    long = plot.melt(
        id_vars=["scenario", "outcome"],
        value_vars=["abundance_detection_rate", "residual_detection_rate"],
        var_name="component", value_name="detection_rate",
    )
    long["component"] = long["component"].map({
        "abundance_detection_rate": "Abundance-mediated pathway",
        "residual_detection_rate": "Organization-associated pathway",
    })
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 8.1), sharey=True)
    for ax, outcome in zip(axes, ["Signed asymmetry", "Symmetric coverage"]):
        block = long[long.outcome == outcome]
        sns.barplot(data=block, x="scenario", y="detection_rate", hue="component", ax=ax,
                    palette=["#F6AE2D", "#33658A"])
        ax.axhline(0.05, color="black", ls="--", lw=1)
        ax.set_title(outcome, fontsize=11)
        ax.set_xlabel(""); ax.set_ylabel("Detection rate")
        ax.tick_params(axis="x", rotation=0, labelsize=8.5)
        ax.set_ylim(0, 1)
        ax.legend_.remove()
    handles, labels_legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(.5, .925), fontsize=10)
    fig.suptitle("Ground-truth point-process validation", weight="bold", fontsize=12, y=.985)
    fig.subplots_adjust(left=.12, right=.98, bottom=.10, top=.84, hspace=.48)
    fig.savefig(OUT / "figure_5_simulation_validation.png", dpi=300)
    plt.close(fig)


def pancreatic_sparsity_audit(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = cells.groupby(["patient", "img", "pathology", "type"]).size().rename("n").reset_index()
    image_counts = counts.pivot_table(index=["patient", "img", "pathology"], columns="type",
                                     values="n", fill_value=0)
    rows = []
    for a, b in combinations(sorted(counts["type"].unique()), 2):
        ok = (image_counts.get(a, 0) >= 10) & (image_counts.get(b, 0) >= 10)
        rows.append({
            "cell_pair": f"{a} × {b}", "n_images": len(image_counts),
            "n_images_both_ge_10": int(ok.sum()), "pct_images_both_ge_10": float(ok.mean()),
            "median_count_a": float(image_counts.get(a, pd.Series([0])).median()),
            "median_count_b": float(image_counts.get(b, pd.Series([0])).median()),
        })
    return counts, pd.DataFrame(rows).sort_values("pct_images_both_ge_10", ascending=False)


def plot_crc_components(results: pd.DataFrame) -> None:
    show = results.loc[(results.abundance_q_by < 0.05) | (results.residual_q_by < 0.05)].copy()
    if show.empty:
        show = results.head(15).copy()
    show = show.head(25).sort_values("total_effect")
    y = np.arange(len(show))
    fig, ax = plt.subplots(figsize=(7.1, max(6.2, 0.38 * len(show) + 1.8)))
    ax.barh(y, show["abundance_component"], color="#F6AE2D", label="Abundance-mediated")
    ax.barh(y, show["abundance_adjusted_residual"], left=show["abundance_component"],
            color="#33658A", label="Organization-associated")
    ax.scatter(show["total_effect"], y, color="black", s=22, zorder=3, label="Total")
    ax.axvline(0, color="black", lw=.8)
    ax.set_yticks(y, show["cell_pair"], fontsize=9)
    ax.set_xlabel("Difference in signed asymmetry (percentage points)")
    ax.legend(frameon=False, ncol=1, loc="lower right", fontsize=9)
    fig.suptitle("CRC: largest total differences without component screening", y=.985, weight="bold", fontsize=11)
    fig.subplots_adjust(left=.39, right=.98, bottom=.09, top=.90)
    fig.savefig(OUT / "figure_6_crc_component_decomposition.png", dpi=300)
    plt.close(fig)


def plot_benchmark(results: pd.DataFrame) -> None:
    """Readable scale-standardized comparison; exact effects remain in CSV."""
    chosen = set(results.loc[results.q_by < .05, "cell_pair"])
    for _, block in results.groupby("method"):
        chosen.update(block.nsmallest(4, "p")["cell_pair"])
    plot = results.loc[results.cell_pair.isin(chosen)].copy()
    plot["standardized_effect"] = plot.groupby("method")["effect"].transform(
        lambda x: (x - x.mean()) / x.std(ddof=0) if x.std(ddof=0) else x * 0
    )
    effect = plot.pivot(index="cell_pair", columns="method", values="standardized_effect")
    qvals = plot.pivot(index="cell_pair", columns="method", values="q_by")
    order = effect.abs().max(axis=1).sort_values(ascending=False).index
    effect, qvals = effect.loc[order], qvals.loc[order]
    labels = {
        "giotto_log2_observed_expected": "Giotto-aligned O/E",
        "squidpy_permutation_z": "Squidpy-aligned z",
        "spicyr_aligned_count_adjusted": "spicyR-aligned",
        "context_conditioned_log2_oe_proxy": "Context proxy",
    }
    effect = effect.rename(columns=labels); qvals = qvals.rename(columns=labels)
    annotation = effect.copy().astype(str)
    for row in effect.index:
        for col in effect.columns:
            annotation.loc[row, col] = f"{effect.loc[row, col]:.1f}" + ("*" if qvals.loc[row, col] < .05 else "")
    fig, ax = plt.subplots(figsize=(7.1, max(6.5, .43 * len(effect) + 1.7)))
    sns.heatmap(effect, cmap="vlag", center=0, annot=annotation, fmt="", ax=ax,
                annot_kws={"fontsize": 9}, cbar_kws={"label": "Within-method standardized effect"})
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_title("Composition-aware benchmark comparison (* BY q<0.05)", pad=14, weight="bold")
    ax.tick_params(axis="x", rotation=18, labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figure_9_method_benchmark.png", dpi=300)
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    save_metric_schematic()

    print("Running ground-truth simulations...")
    sim_detail, sim_summary = run_simulation_study(
        n_replicates=100, n_images_per_group=20, n_boot=199
    )
    sim_detail.to_csv(OUT / "simulation_replicate_results.csv", index=False)
    sim_summary.to_csv(OUT / "simulation_summary.csv", index=False)
    plot_simulation(sim_summary)

    print("Running revised CRC inference...")
    crc_pairs = load_legacy_pair_table("crc")
    crc_all = decompose_pair_table(crc_pairs, n_boot=999, fdr_method="fdr_by", **LEGACY_INFERENCE)
    crc_all.to_csv(OUT / "crc_all_pairs_revised.csv", index=False)
    crc_eligible = decompose_pair_table(
        crc_pairs, n_boot=999, min_cells_per_type=10,
        min_observations_per_group=10, fdr_method="fdr_by", **LEGACY_INFERENCE,
    )
    crc_eligible.to_csv(OUT / "crc_min10_sensitivity.csv", index=False)
    crc_symmetric = decompose_pair_table(
        crc_pairs, outcome="coverage_symmetric", n_boot=999, fdr_method="fdr_by", **LEGACY_INFERENCE,
    )
    crc_symmetric.to_csv(OUT / "crc_symmetric_coverage.csv", index=False)
    plot_crc_components(crc_all)

    print("Auditing pancreatic sparsity...")
    panc_cells = pd.read_csv(DATA / "IPMN1_PDAC2_data_cleaned.csv")
    panc_cells["pathology"] = panc_cells["pathology"].map(
        {v: i for i, v in enumerate(sorted(panc_cells["pathology"].dropna().unique()))}
    )
    panc_counts, panc_pairs = pancreatic_sparsity_audit(panc_cells)
    panc_counts.to_csv(OUT / "pancreatic_cell_counts_by_image.csv", index=False)
    panc_pairs.to_csv(OUT / "pancreatic_pair_eligibility.csv", index=False)

    print("Running composition-aware CRC benchmarks...")
    crc_cells = pd.read_csv(DATA / "CRC_data_cleaned_corrected.csv")
    crc_cells["pathology"] = crc_cells["pathology"].map(
        {v: i for i, v in enumerate(sorted(crc_cells["pathology"].dropna().unique()))}
    )
    benchmark = benchmark_dataset(
        crc_cells, crc_pairs, radius=30.0, n_permutations=49, seed=20260811
    )
    benchmark.to_csv(OUT / "crc_method_benchmark.csv", index=False)
    plot_benchmark(benchmark)

    summary = {
        "simulation_replicates_per_scenario": 100,
        "crc_pairs_analyzed": int(len(crc_all)),
        "crc_abundance_components_by_q05": int((crc_all.abundance_q_by < .05).sum()),
        "crc_residual_components_by_q05": int((crc_all.residual_q_by < .05).sum()),
        "crc_total_effects_by_q05": int((crc_all.total_q_by < .05).sum()),
        "crc_min10_pairs_analyzed": int(len(crc_eligible)),
        "pancreatic_pairs_ge10_in_80pct_images": int((panc_pairs.pct_images_both_ge_10 >= .8).sum()),
        "benchmark_discoveries_by_method": benchmark.groupby("method").apply(
            lambda x: int((x.q_by < .05).sum()), include_groups=False
        ).to_dict(),
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def benchmark_only() -> None:
    """Resume after completed simulation/inference stages."""
    crc_pairs = load_legacy_pair_table("crc")
    crc_cells = pd.read_csv(DATA / "CRC_data_cleaned_corrected.csv")
    crc_cells["pathology"] = crc_cells["pathology"].map(
        {v: i for i, v in enumerate(sorted(crc_cells["pathology"].dropna().unique()))}
    )
    benchmark = benchmark_dataset(
        crc_cells, crc_pairs, radius=30.0, n_permutations=49, seed=20260811
    )
    benchmark.to_csv(OUT / "crc_method_benchmark.csv", index=False)
    plot_benchmark(benchmark)
    crc_all = pd.read_csv(OUT / "crc_all_pairs_revised.csv")
    crc_eligible = pd.read_csv(OUT / "crc_min10_sensitivity.csv")
    panc_pairs = pd.read_csv(OUT / "pancreatic_pair_eligibility.csv")
    summary = {
        "simulation_replicates_per_scenario": 100,
        "crc_pairs_analyzed": int(len(crc_all)),
        "crc_abundance_components_by_q05": int((crc_all.abundance_q_by < .05).sum()),
        "crc_residual_components_by_q05": int((crc_all.residual_q_by < .05).sum()),
        "crc_total_effects_by_q05": int((crc_all.total_q_by < .05).sum()),
        "crc_min10_pairs_analyzed": int(len(crc_eligible)),
        "pancreatic_pairs_ge10_in_80pct_images": int((panc_pairs.pct_images_both_ge_10 >= .8).sum()),
        "benchmark_discoveries_by_method": benchmark.groupby("method")["q_by"].apply(
            lambda x: int((x < .05).sum())
        ).to_dict(),
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    benchmark_only() if "--benchmark-only" in sys.argv else main()
