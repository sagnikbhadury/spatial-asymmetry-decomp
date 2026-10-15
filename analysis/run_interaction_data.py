"""Apply the decomposition to CRC and pancreatic data with an interaction outcome.

The decomposition itself is unchanged -- pathology contrast, abundance arm,
and organization arm are still estimated by ``decompose_pair_table``.  What
changes is the outcome.  Instead of a signed difference of coverage
percentages, whose value is mechanically tied to cell abundance, the outcome
is the cross J-function on the log scale, whose null value is fixed at zero
under spatial independence of the two lineages.

Because the outcome no longer contains abundance as a mathematical
component, the organization arm estimates reorganization at fixed abundance
and its *sign* is mechanistically readable:

    colocalization_emp > 0  ->  the two lineages are closer than independent
                                placement predicts (attraction / shared niche)
    colocalization_emp < 0  ->  further apart than predicted (exclusion)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from asymmetry_decomp.core import decompose_pair_table
from asymmetry_decomp.interaction import build_interaction_table

# The saved 2026-08-11 tables were produced with a normal Wald reference and the bootstrap-mean
# abundance estimate, with degenerate (zero-variance) pairs kept in the q-value families.  The
# package defaults are now the manuscript's primary inference (t_{G-1}, plug-in, degenerate pairs
# excluded), so the options are passed explicitly here to keep these outputs reproducible.
LEGACY_INFERENCE = dict(reference="normal", abundance_estimate="bootstrap_mean", exclude_degenerate=False)
OUT = PROJECT / "revision_outputs"
DATA = PROJECT / "data"
OUT.mkdir(exist_ok=True)

RADIUS = 30.0
PRIMARY = "colocalization_emp"
SECONDARY = "imbalance_emp"


def load_cells(filename: str) -> pd.DataFrame:
    cells = pd.read_csv(DATA / filename)
    cells = cells.dropna(subset=["type", "X", "Y"]).copy()
    cells["type"] = cells["type"].astype(str)
    levels = sorted(cells["pathology"].dropna().unique())
    cells["pathology"] = cells["pathology"].map({v: i for i, v in enumerate(levels)})
    return cells


def support_report(table: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Images per pathology group with a usable outcome, per pair."""
    ok = table.dropna(subset=[outcome])
    counts = ok.pivot_table(index="cell_pair", columns="pathology",
                            values="obs_id", aggfunc="count").fillna(0)
    counts.columns = [f"n_images_group_{int(c)}" for c in counts.columns]
    counts["n_images_total"] = counts.sum(axis=1)
    return counts.reset_index()


def add_bh(results: pd.DataFrame) -> pd.DataFrame:
    """Add Benjamini--Hochberg alongside the Benjamini--Yekutieli columns."""
    from statsmodels.stats.multitest import multipletests

    for arm in ("total", "abundance", "residual"):
        p = results[f"{arm}_p"].to_numpy(float)
        q = np.full(len(p), np.nan)
        valid = np.isfinite(p)
        if valid.any():
            q[valid] = multipletests(p[valid], method="fdr_bh")[1]
        results[f"{arm}_q_bh"] = q
    return results


def mechanism_label(row: pd.Series) -> str:
    """Read the direction of the organization arm as a spatial mechanism."""
    if not np.isfinite(row["abundance_adjusted_residual"]):
        return "unestimated"
    if row["residual_q_by"] >= 0.05 and row["residual_q_bh"] >= 0.05:
        return "no organization signal"
    return ("increased co-localization" if row["abundance_adjusted_residual"] > 0
            else "increased exclusion")


def analyze(name: str, cells: pd.DataFrame, min_images: int = 10) -> dict:
    print(f"\n=== {name} ===")
    print(f"cells {len(cells):,} | images {cells.img.nunique()} | "
          f"patients {cells.patient.nunique()} | types {cells.type.nunique()}")

    print("building interaction table ...", flush=True)
    table = build_interaction_table(cells, radius=RADIUS)
    table.to_csv(OUT / f"{name}_interaction_table.csv", index=False)

    support = support_report(table, PRIMARY)
    support.to_csv(OUT / f"{name}_interaction_support.csv", index=False)
    n_possible = table.cell_pair.nunique()
    n_supported = int(((support.filter(like="n_images_group_") >= min_images)
                       .all(axis=1)).sum())
    print(f"pairs observed {n_possible} | pairs with >={min_images} images "
          f"in both groups {n_supported}")

    results = {}
    for outcome in (PRIMARY, SECONDARY):
        res = decompose_pair_table(
            table.dropna(subset=[outcome]), outcome=outcome, n_boot=999,
            cluster_column="patient", min_observations_per_group=min_images,
            fdr_method="fdr_by", **LEGACY_INFERENCE,
        )
        if res.empty:
            print(f"  {outcome}: no estimable pairs")
            continue
        res = add_bh(res)
        res["mechanism"] = res.apply(mechanism_label, axis=1)
        res.to_csv(OUT / f"{name}_interaction_{outcome}.csv", index=False)
        results[outcome] = res

        print(f"\n  outcome = {outcome}  ({len(res)} pairs)")
        for arm in ("total", "abundance", "residual"):
            by = int((res[f"{arm}_q_by"] < 0.05).sum())
            bh = int((res[f"{arm}_q_bh"] < 0.05).sum())
            print(f"    {arm:<10} BY q<0.05: {by:3d}   BH q<0.05: {bh:3d}")

    return {"table": table, "support": support, "results": results,
            "n_supported": n_supported}


def show_top(res: pd.DataFrame, name: str, outcome: str, k: int = 12) -> None:
    cols = ["cell_pair", "n_obs", "n_patients", "total_effect",
            "abundance_component", "abundance_adjusted_residual",
            "residual_p", "residual_q_bh", "residual_q_by", "mechanism"]
    show = res.reindex(columns=cols).nsmallest(k, "residual_p")
    print(f"\n--- {name} / {outcome}: strongest organization arms ---")
    print(show.round(4).to_string(index=False))


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    summary: dict = {"radius": RADIUS, "primary_outcome": PRIMARY}

    crc = analyze("crc", load_cells("CRC_data_cleaned_corrected.csv"))
    if PRIMARY in crc["results"]:
        show_top(crc["results"][PRIMARY], "CRC", PRIMARY)
    panc = analyze("pancreatic", load_cells("IPMN1_PDAC2_data_cleaned.csv"))
    if PRIMARY in panc["results"]:
        show_top(panc["results"][PRIMARY], "Pancreas", PRIMARY)

    for name, blob in (("crc", crc), ("pancreatic", panc)):
        entry = {"pairs_supported": blob["n_supported"]}
        for outcome, res in blob["results"].items():
            entry[outcome] = {
                "pairs_analyzed": int(len(res)),
                "total_by": int((res.total_q_by < 0.05).sum()),
                "abundance_by": int((res.abundance_q_by < 0.05).sum()),
                "organization_by": int((res.residual_q_by < 0.05).sum()),
                "organization_bh": int((res.residual_q_bh < 0.05).sum()),
            }
        summary[name] = entry

    (OUT / "interaction_analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
