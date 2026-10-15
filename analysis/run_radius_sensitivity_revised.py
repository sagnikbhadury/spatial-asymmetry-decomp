"""Re-estimate CRC decomposition at 10--50 micrometers with revised inference."""

from pathlib import Path
import sys

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from asymmetry_decomp.core import decompose_pair_table

# The saved 2026-08-11 tables were produced with a normal Wald reference and the bootstrap-mean
# abundance estimate, with degenerate (zero-variance) pairs kept in the q-value families.  The
# package defaults are now the manuscript's primary inference (t_{G-1}, plug-in, degenerate pairs
# excluded), so the options are passed explicitly here to keep these outputs reproducible.
LEGACY_INFERENCE = dict(reference="normal", abundance_estimate="bootstrap_mean", exclude_degenerate=False)
SOURCE = PROJECT / "legacy_results" / "CRC_sensitivity_analysis"
OUT = PROJECT / "revision_outputs"


def harmonize(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["coverage_a_by_b"] = d["b_to_a_pct"]
    d["coverage_b_by_a"] = d["a_to_b_pct"]
    d["coverage_symmetric"] = 0.5 * (d["a_to_b_pct"] + d["b_to_a_pct"])
    return d


def main() -> None:
    all_results = []
    for radius in (10, 20, 30, 40, 50):
        source = SOURCE / f"threshold_{radius}um" / "decomposition_data.csv"
        pairs = harmonize(pd.read_csv(source))
        result = decompose_pair_table(pairs, n_boot=499, fdr_method="fdr_by", **LEGACY_INFERENCE)
        result["radius_um"] = radius
        result.to_csv(OUT / f"crc_radius_{radius}um_revised.csv", index=False)
        all_results.append(result)
        print(radius, len(result), (result.total_q_by < .05).sum(),
              (result.abundance_q_by < .05).sum(), (result.residual_q_by < .05).sum())
    pd.concat(all_results, ignore_index=True).to_csv(
        OUT / "crc_radius_sensitivity_revised.csv", index=False
    )


if __name__ == "__main__":
    main()
