"""Scan the organization arm across neighbourhood radii.

The coordinates in both cohorts are camera pixels, not microns.  Mean
nearest-neighbour spacing is ~37 coordinate units, which for solid-tumour
tissue corresponds to roughly 14 um, implying ~0.38 um per unit -- the
CODEX/PhenoCycler pixel pitch.  The analysis radius of 30 coordinate units
used throughout the manuscript is therefore about 11 um, close to a single
cell diameter, rather than the 30 um the text reports.  A genuine 30 um
neighbourhood is about 80 units.

Because the organization arm is estimated from the patient-clustered
sandwich standard error rather than the bootstrap, this scan skips the
bootstrap entirely and is fast.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from asymmetry_decomp.core import _design, _ols_coef_se_p
from asymmetry_decomp.interaction import build_interaction_table

OUT = PROJECT / "revision_outputs"
DATA = PROJECT / "data"

#: Coordinate units (~0.38 um each).  30 units is the manuscript's radius.
RADII = [30.0, 50.0, 80.0, 110.0]
UNIT_UM = 0.377
OUTCOME = "colocalization_emp"


def load_cells(filename: str) -> pd.DataFrame:
    cells = pd.read_csv(DATA / filename).dropna(subset=["type", "X", "Y"]).copy()
    cells["type"] = cells["type"].astype(str)
    levels = sorted(cells["pathology"].dropna().unique())
    cells["pathology"] = cells["pathology"].map({v: i for i, v in enumerate(levels)})
    return cells


def organization_arm(table: pd.DataFrame, outcome: str,
                     min_images: int = 10) -> pd.DataFrame:
    """Adjusted pathology coefficient per pair, patient-clustered."""
    rows = []
    for pair, block in table.dropna(subset=[outcome]).groupby("cell_pair"):
        counts = block["pathology"].value_counts()
        if len(counts) != 2 or counts.min() < min_images:
            continue
        p = block["pathology"].to_numpy(float)
        m1 = block["log_count_a"].to_numpy(float)
        m2 = block["log_count_b"].to_numpy(float)
        y = block[outcome].to_numpy(float)
        clusters = block["patient"].to_numpy()
        total, _, total_p = _ols_coef_se_p(_design(p), y, clusters=clusters)
        est, se, pval = _ols_coef_se_p(_design(p, m1, m2), y, clusters=clusters)
        rows.append({"cell_pair": pair, "n_obs": len(block),
                     "n_patients": block["patient"].nunique(),
                     "total_effect": total, "total_p": total_p,
                     "organization": est, "organization_se": se,
                     "organization_p": pval})
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    for col, method in (("q_bh", "fdr_bh"), ("q_by", "fdr_by")):
        res[col] = multipletests(res["organization_p"], method=method)[1]
    return res.sort_values("organization_p").reset_index(drop=True)


def main() -> None:
    pd.set_option("display.width", 250)
    all_rows = []
    for name, filename in (("crc", "CRC_data_cleaned_corrected.csv"),
                           ("pancreatic", "IPMN1_PDAC2_data_cleaned.csv")):
        cells = load_cells(filename)
        for radius in RADII:
            table = build_interaction_table(cells, radius=radius)
            res = organization_arm(table, OUTCOME)
            if res.empty:
                print(f"{name} r={radius:.0f}: no estimable pairs")
                continue
            res.insert(0, "radius_units", radius)
            res.insert(1, "radius_um_approx", round(radius * UNIT_UM, 1))
            res.insert(2, "cohort", name)
            all_rows.append(res)
            print(f"{name:>10} r={radius:5.0f} units (~{radius * UNIT_UM:4.1f} um) | "
                  f"pairs {len(res):3d} | "
                  f"organization BH q<0.05: {int((res.q_bh < 0.05).sum()):3d} | "
                  f"BY q<0.05: {int((res.q_by < 0.05).sum()):3d} | "
                  f"min p {res.organization_p.min():.3g}", flush=True)

    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(OUT / "interaction_radius_scan.csv", index=False)

    print("\n=== Pairs with an organization signal at BH q<0.05, any radius ===")
    hits = combined[combined.q_bh < 0.05].copy()
    if hits.empty:
        print("none")
    else:
        hits["mechanism"] = np.where(hits["organization"] > 0,
                                     "increased co-localization", "increased exclusion")
        print(hits[["cohort", "radius_um_approx", "cell_pair", "n_obs", "n_patients",
                    "total_effect", "organization", "organization_p", "q_bh", "q_by",
                    "mechanism"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
