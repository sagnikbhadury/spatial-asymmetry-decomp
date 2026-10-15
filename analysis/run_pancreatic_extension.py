"""Additional pancreatic analyses used for the symmetric CRC/PANC presentation."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from asymmetry_decomp.benchmark import benchmark_dataset
from asymmetry_decomp.core import build_pair_table, decompose_pair_table

# The saved 2026-08-11 tables were produced with a normal Wald reference and the bootstrap-mean
# abundance estimate, with degenerate (zero-variance) pairs kept in the q-value families.  The
# package defaults are now the manuscript's primary inference (t_{G-1}, plug-in, degenerate pairs
# excluded), so the options are passed explicitly here to keep these outputs reproducible.
LEGACY_INFERENCE = dict(reference="normal", abundance_estimate="bootstrap_mean", exclude_degenerate=False)

DATA = PROJECT / "data"
OUT = PROJECT / "revision_outputs"
RADII = (10, 20, 30, 40, 50)


def pair_support(cells: pd.DataFrame) -> pd.DataFrame:
    types = sorted(cells["type"].dropna().unique())
    counts = cells.groupby(["patient", "img", "pathology", "type"]).size().unstack(fill_value=0)
    for cell_type in types:
        if cell_type not in counts:
            counts[cell_type] = 0
    rows = []
    for a, b in combinations(types, 2):
        both = (counts[a] > 0) & (counts[b] > 0)
        both10 = (counts[a] >= 10) & (counts[b] >= 10)
        rows.append({
            "cell_a": a,
            "cell_b": b,
            "cell_pair": f"{a} × {b}",
            "n_images_total": len(counts),
            "n_images_both_present": int(both.sum()),
            "n_images_both_ge_10": int(both10.sum()),
            "n_ipmn_both_present": int((both & (counts.index.get_level_values("pathology") == 0)).sum()),
            "n_pdac_both_present": int((both & (counts.index.get_level_values("pathology") == 1)).sum()),
            "pct_images_both_present": float(both.mean()),
            "pct_images_both_ge_10": float(both10.mean()),
        })
    return pd.DataFrame(rows).sort_values("n_images_both_present", ascending=False)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cells = pd.read_csv(DATA / "PANC_cells_base_types.csv")
    cells["pathology"] = pd.to_numeric(cells["pathology"], errors="raise").astype(int)

    support = pair_support(cells)
    support.to_csv(OUT / "pancreatic_base_lineage_pair_support.csv", index=False)

    radius_results = []
    pair_tables = {}
    for radius in RADII:
        table = build_pair_table(cells, radius=float(radius))
        pair_tables[radius] = table
        table.to_csv(OUT / f"pancreatic_radius_{radius}um_pair_table.csv", index=False)
        result = decompose_pair_table(
            table,
            n_boot=999,
            cluster_column="patient",
            min_observations_per_group=10,
            fdr_method="fdr_by",
            seed=123,
            **LEGACY_INFERENCE,
        )
        result["radius_um"] = radius
        radius_results.append(result)
    pd.concat(radius_results, ignore_index=True).to_csv(
        OUT / "pancreatic_radius_sensitivity.csv", index=False
    )

    focus_pair = "CD4 T cell × CD8 T cell"
    focus_table = pair_tables[30].loc[pair_tables[30]["cell_pair"] == focus_pair].copy()
    benchmark = benchmark_dataset(
        cells,
        focus_table,
        radius=30.0,
        n_permutations=49,
        seed=20260811,
    )
    benchmark.to_csv(OUT / "pancreatic_method_benchmark.csv", index=False)
    print(support.to_string(index=False))
    print(pd.concat(radius_results, ignore_index=True).to_string(index=False))
    print(benchmark.to_string(index=False))


if __name__ == "__main__":
    main()
