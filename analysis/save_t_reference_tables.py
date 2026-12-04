"""Save the t_{G-1}-reference p/q values that the manuscript prints but no saved table stored.

The 2026-08-11 tables carry Wald p-values against a normal reference. The manuscript reports
t_{G-1}-reference values (G = number of patients), which recompute_t_reference.py printed but
did not save for the radius, minimum-count, symmetric-coverage and pancreatic-radius analyses.
Found by the 2026-11-20 QC audit (qc/qc_tref.py); this script writes them.

Outputs (revision_outputs/):
  t_reference_crc_radius.csv            per radius and pair, non-degenerate pairs only
  t_reference_crc_radius_counts.csv     discoveries per radius (Table 4)
  t_reference_crc_min10.csv             minimum-count sensitivity (Section 6)
  t_reference_crc_symmetric.csv         symmetric-coverage decomposition (Section 6 conclusion)
  t_reference_pancreatic_radius.csv     Table 8 p-values and plug-in abundance pathway
  t_reference_pancreatic_min10.csv      Table 6, last three rows
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests

OUT = Path(__file__).resolve().parents[1] / "revision_outputs"


def tp(est, se, g):
    return 2 * student_t.sf(np.abs(np.asarray(est, float) / np.asarray(se, float)), np.asarray(g, float) - 1)


def by(p):
    return multipletests(p, method="fdr_by")[1]


def main() -> None:
    d = pd.read_csv(OUT / "crc_radius_sensitivity_revised.csv")
    deg = (d.residual_se == 0) | (d.total_se == 0) | ~np.isfinite(d.residual_se)
    rows, counts = [], []
    for rad, b in d[~deg].groupby("radius_um"):
        x = b[["radius_um", "cell_pair", "total_effect", "abundance_adjusted_residual"]].copy()
        x["abundance_plugin"] = b.total_effect - b.abundance_adjusted_residual
        x["total_p_t"] = tp(b.total_effect, b.total_se, b.n_patients)
        x["org_p_t"] = tp(b.abundance_adjusted_residual, b.residual_se, b.n_patients)
        x["total_q_t"], x["org_q_t"] = by(x.total_p_t), by(x.org_p_t)
        rows.append(x)
        counts.append({"radius_um": rad, "pairs": len(b), "degenerate_excluded": int((d.radius_um == rad).sum() - len(b)),
                       "total_discoveries_t": int((x.total_q_t < .05).sum()), "org_discoveries_t": int((x.org_q_t < .05).sum())})
    pd.concat(rows).to_csv(OUT / "t_reference_crc_radius.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "t_reference_crc_radius_counts.csv", index=False)

    for src, dst in (("crc_min10_sensitivity.csv", "t_reference_crc_min10.csv"), ("crc_symmetric_coverage.csv", "t_reference_crc_symmetric.csv")):
        m = pd.read_csv(OUT / src)
        o = m[["cell_pair", "n_obs", "n_patients", "total_effect", "abundance_adjusted_residual"]].copy()
        o["total_p_t"] = tp(m.total_effect, m.total_se, m.n_patients)
        o["org_p_t"] = tp(m.abundance_adjusted_residual, m.residual_se, m.n_patients)
        o["total_q_t"], o["org_q_t"] = by(o.total_p_t), by(o.org_p_t)
        o.sort_values("total_q_t").to_csv(OUT / dst, index=False)

    for src, dst in (("pancreatic_radius_sensitivity.csv", "t_reference_pancreatic_radius.csv"),
                     ("pancreatic_corrected_min10_sensitivity.csv", "t_reference_pancreatic_min10.csv")):
        p = pd.read_csv(OUT / src)
        o = p[[c for c in ("radius_um", "n_obs", "n_patients", "total_effect", "abundance_adjusted_residual") if c in p]].copy()
        o["abundance_plugin"] = p.total_effect - p.abundance_adjusted_residual
        o["total_p_t"] = tp(p.total_effect, p.total_se, p.n_patients)
        o["org_p_t"] = tp(p.abundance_adjusted_residual, p.residual_se, p.n_patients)
        crit = student_t.ppf(.975, p.n_patients - 1)
        o["org_ci_low"] = p.abundance_adjusted_residual - crit * p.residual_se
        o["org_ci_high"] = p.abundance_adjusted_residual + crit * p.residual_se
        o.to_csv(OUT / dst, index=False)
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    main()
