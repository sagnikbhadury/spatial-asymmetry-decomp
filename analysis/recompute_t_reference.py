"""Recompute the CRC q-values with the manuscript's primary inference from the saved tables.

Two corrections to the 2026-08-11 tables, both made during the 2026-10-14 review:

1. t_{G-1} reference.  crc_all_pairs_revised.csv carries Wald p-values from a normal reference.
   With G = 35 patient clusters the manuscript uses t_{G-1}; this script recomputes the total and
   organization p-values from the saved coefficients and CR1 standard errors and the BY q-values
   over the analysed pairs (review_crc_primary_t_reference.csv).

2. Degenerate pairs.  At short radii some pairs have an outcome that is identically zero in every
   image (zero standard error, p = 0, q = 0).  They carry no evidence.  For each radius the BY
   q-values are recomputed over the non-degenerate pairs only, with the p-values as saved in
   crc_radius_sensitivity_revised.csv (crc_radius_sensitivity_nondegenerate_q.csv); the t-reference
   discovery counts by radius quoted in the manuscript are printed as well.

Inputs: revision_outputs/crc_all_pairs_revised.csv, revision_outputs/crc_radius_sensitivity_revised.csv
Outputs: revision_outputs/review_crc_primary_t_reference.csv,
         revision_outputs/crc_radius_sensitivity_nondegenerate_q.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "revision_outputs"


def t_pvalue(estimate: pd.Series, se: pd.Series, n_clusters: pd.Series) -> np.ndarray:
    z = estimate.to_numpy(float) / se.to_numpy(float)
    return 2.0 * student_t.sf(np.abs(z), df=n_clusters.to_numpy(float) - 1)


def by_q(p: np.ndarray) -> np.ndarray:
    return multipletests(p, method="fdr_by")[1]


def primary_t_reference() -> pd.DataFrame:
    d = pd.read_csv(OUT / "crc_all_pairs_revised.csv")
    out = pd.DataFrame({"cell_pair": d["cell_pair"]})
    out["total_p_t"] = t_pvalue(d["total_effect"], d["total_se"], d["n_patients"])
    out["total_q_t"] = by_q(out["total_p_t"].to_numpy())
    out["org_p_t"] = t_pvalue(d["abundance_adjusted_residual"], d["residual_se"], d["n_patients"])
    out["org_q_t"] = by_q(out["org_p_t"].to_numpy())
    return out


def nondegenerate_radius_q() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(OUT / "crc_radius_sensitivity_revised.csv")
    degenerate = (d["residual_se"] == 0) | (d["total_se"] == 0) | ~np.isfinite(d["residual_se"])
    keep = d.loc[~degenerate].copy()
    rows, counts = [], []
    for radius, block in keep.groupby("radius_um", sort=True):
        q = pd.DataFrame({"radius_um": radius, "cell_pair": block["cell_pair"]})
        for family, col in (("total", "total_p"), ("abundance", "abundance_p"), ("residual", "residual_p")):
            q[f"{family}_q_by_nondegenerate"] = by_q(block[col].to_numpy(float))
        rows.append(q)
        total_t = by_q(t_pvalue(block["total_effect"], block["total_se"], block["n_patients"]))
        org_t = by_q(t_pvalue(block["abundance_adjusted_residual"], block["residual_se"], block["n_patients"]))
        counts.append({"radius_um": radius, "pairs": len(block), "degenerate_excluded": int((d["radius_um"] == radius).sum() - len(block)),
                       "total_q_by_lt_05_normal": int((q["total_q_by_nondegenerate"] < .05).sum()),
                       "residual_q_by_lt_05_normal": int((q["residual_q_by_nondegenerate"] < .05).sum()),
                       "total_q_by_lt_05_t": int((total_t < .05).sum()), "residual_q_by_lt_05_t": int((org_t < .05).sum())})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(counts)


def main() -> None:
    primary = primary_t_reference()
    primary.to_csv(OUT / "review_crc_primary_t_reference.csv", index=False)
    print(f"CRC primary, t reference: {len(primary)} pairs; total q < 0.05: {(primary.total_q_t < .05).sum()}; "
          f"organization q < 0.05: {(primary.org_q_t < .05).sum()}; smallest total q {primary.total_q_t.min():.3f}")
    nd, counts = nondegenerate_radius_q()
    nd.to_csv(OUT / "crc_radius_sensitivity_nondegenerate_q.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
