"""Analyses added after the 2026-10-14 four-perspective review.

A. Specification sensitivity of the organization-associated pathway for the two headline pairs
   (linear no-interaction primary model; exposure x mediator interaction with natural direct and
   indirect effects; quadratic log counts; log-count difference only; minimum-count subset), with
   CR1 patient-clustered standard errors and t_{G-1} reference, and a patient bootstrap for the
   interaction-model effects.
B. Abundance family with B = 9999 patient-bootstrap resamples (the two-sided bootstrap p-value has
   a floor of 2/(B+1), 0.002 at B = 999), for all CRC pairs with at least 10 images per group and
   the pancreatic pair; q-values recomputed; total and organization p-values with t_{G-1}.
C. Decomposition of each directional coverage and of symmetric coverage for the two headline pairs.
D. Simulation with a patient random effect (two images per patient), analysed with patient-clustered
   inference and the patient bootstrap, for the five scenarios.
E. Mediator overlap figure (log counts by group) for the two headline pairs.

The estimators live in asymmetry_decomp.inference; this script only loads the pair tables, sets
the seeds and writes the files.  Stages can be selected on the command line, e.g.
``python analysis/run_review_analyses.py A C E`` (default: all).

Inputs: legacy_results/CRC_sensitivity_analysis/threshold_30um/decomposition_data.csv (public CRC
cohort, 30-unit pair table) and revision_outputs/pancreatic_corrected_pair_table.csv (pancreatic
cohort; not distributed, see data/README.md).

Outputs (revision_outputs/): review_specification_sensitivity.csv, review_abundance_B9999_crc.csv,
review_abundance_B9999_panc.csv, review_directional_decomposition.csv,
review_clustered_simulation_summary.csv, review_clustered_simulation_replicates.csv,
review_figures/fig_mediator_overlap.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from asymmetry_decomp.inference import (  # noqa: E402
    abundance_family,
    clustered_simulation,
    directional,
    specification_sensitivity,
)

OUT = PROJECT / "revision_outputs"
FIG = OUT / "review_figures"
FIG.mkdir(exist_ok=True)
PANC_PAIR = "CD4 T cell × CD8 T cell"
CRC_PAIR = "B cells × CD163+ macros"


# ----------------------------------------------------------------------------- data
def load_crc_pairs() -> pd.DataFrame:
    d = pd.read_csv(PROJECT / "legacy_results" / "CRC_sensitivity_analysis" / "threshold_30um" / "decomposition_data.csv")
    codes = {v: i for i, v in enumerate(sorted(d["pathology"].dropna().unique()))}
    d["pathology"] = d["pathology"].map(codes)
    d["coverage_a_by_b"] = d["b_to_a_pct"]
    d["coverage_b_by_a"] = d["a_to_b_pct"]
    d["coverage_symmetric"] = 0.5 * (d["a_to_b_pct"] + d["b_to_a_pct"])
    return d


def load_panc_pairs() -> pd.DataFrame:
    return pd.read_csv(OUT / "pancreatic_corrected_pair_table.csv")


# ----------------------------------------------------------------------------- E. mediator overlap figure
def mediator_overlap_figure(panc: pd.DataFrame, crc: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "legend.fontsize": 8, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), constrained_layout=True)
    for ax, d, labels, title, names in ((axes[0], crc, ("CLR", "DII"), "A", ("log(B cells + 1)", "log(CD163+ macrophages + 1)")),
                                        (axes[1], panc, ("IPMN", "PDAC"), "B", ("log(CD4 T cells + 1)", "log(CD8 T cells + 1)"))):
        for g, (lab, fc, ec, hatch) in enumerate(((labels[0], "white", "black", "//"), (labels[1], "#4D4D4D", "black", None))):
            s = d[d.pathology == g]
            ax.scatter(s.log_count_a, s.log_count_b, s=18, facecolors=fc, edgecolors=ec, linewidths=0.6, hatch=hatch, label=f"{lab} (n = {len(s)} images)", alpha=0.9)
        ax.axvline(np.log1p(10), color="grey", ls=":", lw=0.8); ax.axhline(np.log1p(10), color="grey", ls=":", lw=0.8)
        ax.set_xlabel(names[0]); ax.set_ylabel(names[1]); ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIG / "fig_mediator_overlap.png", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(stages: set[str]) -> None:
    crc_all = load_crc_pairs()
    panc_all = load_panc_pairs()
    crc = crc_all[crc_all.cell_pair == CRC_PAIR].reset_index(drop=True)
    panc = panc_all[panc_all.cell_pair == PANC_PAIR].reset_index(drop=True)
    pd.set_option("display.width", 250)

    if "A" in stages:
        print("=== A. specification sensitivity", flush=True)
        spec = pd.DataFrame(specification_sensitivity(panc, "Pancreatic CD4-CD8", 101) + specification_sensitivity(crc, "CRC B cells-CD163+ macrophages", 102))
        spec.to_csv(OUT / "review_specification_sensitivity.csv", index=False)
        print(spec.round(4).to_string())

    if "C" in stages:
        print("=== C. directional decompositions", flush=True)
        dirs = pd.DataFrame(directional(panc, "Pancreatic CD4-CD8", 201) + directional(crc, "CRC B cells-CD163+ macrophages", 202))
        dirs.to_csv(OUT / "review_directional_decomposition.csv", index=False)
        print(dirs.round(4).to_string())

    if "E" in stages:
        print("=== E. mediator overlap figure", flush=True)
        mediator_overlap_figure(panc, crc)

    if "B" in stages or "Bpanc" in stages:
        print("=== B. abundance family with B = 9999 (pancreatic)", flush=True)
        panc_b = abundance_family(panc_all, 9999, 301)
        panc_b.to_csv(OUT / "review_abundance_B9999_panc.csv", index=False)
        print(panc_b.round(4).T.to_string())
    if "B" in stages or "Bcrc" in stages:
        print("=== B. abundance family with B = 9999 (CRC)", flush=True)
        crc_b = abundance_family(crc_all, 9999, 302)
        crc_b.to_csv(OUT / "review_abundance_B9999_crc.csv", index=False)
        print("CRC pairs:", len(crc_b), "abundance q<0.05:", (crc_b.abundance_q < .05).sum(), "total q<0.05:", (crc_b.total_q < .05).sum(), "organization q<0.05:", (crc_b.organization_q < .05).sum())
        print(crc_b.sort_values("abundance_q").head(6)[["cell_pair", "abundance_plugin", "abundance_p_boot", "abundance_q", "total_q", "organization_q"]].round(4).to_string())

    if "D" in stages:
        print("=== D. clustered simulation", flush=True)
        rep, summ = clustered_simulation()
        rep.to_csv(OUT / "review_clustered_simulation_replicates.csv", index=False)
        summ.to_csv(OUT / "review_clustered_simulation_summary.csv", index=False)
        print(summ.round(3).to_string())
    print("done", flush=True)


if __name__ == "__main__":
    main(set(sys.argv[1:]) or {"A", "B", "C", "D", "E"})
