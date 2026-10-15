"""Mediator path coefficients, mediator overlap by group, and bootstrap intervals for the
ratio of the abundance pathway to the total, for the two headline pairs.

Pairs: pancreatic CD4 T cell x CD8 T cell (revision_outputs/pancreatic_corrected_pair_table.csv,
not distributed) and CRC B cells x CD163+ macros (legacy_results/CRC_sensitivity_analysis/
threshold_30um/decomposition_data.csv, the 30-unit pair table used by the primary CRC analysis).
CR1 patient-clustered standard errors with a t_{G-1} reference, as in the manuscript tables;
999 patient-bootstrap resamples.

Outputs: revision_outputs/mediator_paths.csv, revision_outputs/mediator_distribution.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from asymmetry_decomp.inference import mediator_distribution, mediator_paths  # noqa: E402

OUT = PROJECT / "revision_outputs"
N_BOOT = 999


def load_crc() -> pd.DataFrame:
    d = pd.read_csv(PROJECT / "legacy_results" / "CRC_sensitivity_analysis" / "threshold_30um" / "decomposition_data.csv")
    d = d[d.cell_pair == "B cells × CD163+ macros"].copy()
    codes = {v: i for i, v in enumerate(sorted(d["pathology"].dropna().unique()))}
    d["pathology"] = d["pathology"].map(codes)
    d["coverage_a_by_b"] = d["b_to_a_pct"]
    d["coverage_b_by_a"] = d["a_to_b_pct"]
    d["coverage_symmetric"] = 0.5 * (d["a_to_b_pct"] + d["b_to_a_pct"])
    d["cohort"] = "CRC"
    return d


def load_panc() -> pd.DataFrame:
    d = pd.read_csv(OUT / "pancreatic_corrected_pair_table.csv")
    d = d[d.cell_pair == "CD4 T cell × CD8 T cell"].copy()
    d["cohort"] = "Pancreatic"
    return d


def main() -> None:
    crc, panc = load_crc(), load_panc()
    res = pd.DataFrame([
        {"cohort": d["cohort"].iloc[0], "pair": d["cell_pair"].iloc[0], **mediator_paths(d, n_boot=N_BOOT, seed=123)}
        for d in (panc, crc)
    ])
    res.to_csv(OUT / "mediator_paths.csv", index=False)
    dist = pd.DataFrame(
        [{"cohort": "Pancreatic", "pair": panc["cell_pair"].iloc[0], **r} for r in mediator_distribution(panc, "IPMN", "PDAC")]
        + [{"cohort": "CRC", "pair": crc["cell_pair"].iloc[0], **r} for r in mediator_distribution(crc, "CLR", "DII")]
    )
    dist.to_csv(OUT / "mediator_distribution.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.T.to_string())
    print(dist.round(3).to_string())


if __name__ == "__main__":
    main()
