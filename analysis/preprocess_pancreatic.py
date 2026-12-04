"""Rebuild pancreatic phenotypes as one row per physical cell.

The legacy R script pivoted every positive phenotype/descriptor column into a
row, which duplicated cells and treated PD-L1 descriptor combinations as cell
types. This script assigns one mutually exclusive base type from lineage columns
only. `PDL1_CD3`, `PDL1_CD8`, and `PDL1_FoxP3` are excluded from assignment and
all spatial analyses; they are retained only in the audit export.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from asymmetry_decomp.core import build_pair_table, decompose_pair_table

# The saved 2026-08-11 tables were produced with a normal Wald reference and the bootstrap-mean
# abundance estimate, with degenerate (zero-variance) pairs kept in the q-value families.  The
# package defaults are now the manuscript's primary inference (t_{G-1}, plug-in, degenerate pairs
# excluded), so the options are passed explicitly here to keep these outputs reproducible.
LEGACY_INFERENCE = dict(reference="normal", abundance_estimate="bootstrap_mean", exclude_degenerate=False)

# Folder with the source phenotype exports (not distributed); set PANC_SOURCE_ROOT.
SOURCE_ROOT = Path(os.environ.get("PANC_SOURCE_ROOT", "data/PanC Path"))
OUT = PROJECT / "revision_outputs"
DATA = PROJECT / "data"
FLAGS = ["Treg", "APC", "Epithelial", "HelperT", "PDL1_CD3", "PDL1_CD8",
         "PDL1_FoxP3", "CD4", "CTLs"]


def assign_base_type(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return mutually exclusive type and an audit reason.

    The available segmentation exports contain derived Boolean indicators, not
    the original five-marker string. Conflicts are therefore handled
    conservatively and recorded rather than silently duplicated.
    """
    b = frame[FLAGS].eq("pos")
    result = pd.Series("Ignore/other", index=frame.index, dtype="object")
    reason = pd.Series("no supported lineage marker", index=frame.index, dtype="object")

    # Lineage-only hierarchy. PD-L1 combination flags do not participate.
    macrophage = b.APC
    result.loc[macrophage] = "CD163 macrophage"
    reason.loc[macrophage] = "APC/CD163 lineage"

    epithelial = b.Epithelial & ~b.APC
    result.loc[epithelial] = "Epithelial"
    reason.loc[epithelial] = "PanCK/epithelial lineage"

    available = ~(b.APC | b.Epithelial)
    treg = available & b.Treg
    result.loc[treg] = "Regulatory T cell"
    reason.loc[treg] = "Treg lineage"

    cd8 = available & ~b.Treg & b.CTLs
    result.loc[cd8] = "CD8 T cell"
    reason.loc[cd8] = "CD3+CD8+ lineage"

    helper = available & ~b.Treg & (b.HelperT | b.CD4) & ~b.CTLs
    result.loc[helper] = "CD4 T cell"
    reason.loc[helper] = "CD3+CD8-FoxP3- lineage"

    lineage_positive = b[["Treg", "APC", "Epithelial", "HelperT", "CD4", "CTLs"]].any(axis=1)
    conflict = (result == "Ignore/other") & lineage_positive
    reason.loc[conflict] = "unsupported or conflicting marker combination"
    return result, reason


def process_folder(folder: Path, pathology: int, name: str) -> pd.DataFrame:
    rows = []
    for file in sorted(folder.glob("*_cell_seg_data.txt")):
        match = re.match(r"^(\d+)_(\d+)", file.name)
        if not match:
            continue
        patient_number, image_number = match.groups()
        image_letter = chr(ord("A") + int(image_number) - 1)
        d = pd.read_csv(file, sep="\t")
        for column in FLAGS:
            if column not in d:
                d[column] = "neg"
        d["type"], d["assignment_reason"] = assign_base_type(d)
        d["pathology"] = pathology
        d["pathology_name"] = name
        d["patient_num"] = int(patient_number)
        d["patient"] = f"{name}_{patient_number}"
        d["img"] = f"{patient_number}_{image_letter}"
        d["X"] = d["Cell.X.Position"]
        d["Y"] = d["Cell.Y.Position"]
        d["pdl1_positive"] = d[["PDL1_CD3", "PDL1_CD8", "PDL1_FoxP3"]].eq("pos").any(axis=1)
        d["foxp3_descriptor_positive"] = d["PDL1_FoxP3"].eq("pos")
        rows.append(d[["pathology", "pathology_name", "patient", "patient_num", "img",
                       "X", "Y", "type", "pdl1_positive", "foxp3_descriptor_positive",
                       "assignment_reason", *FLAGS]])
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    OUT.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    ipmn = process_folder(SOURCE_ROOT / "IPMN" / "Full_Def_Files", 0, "IPMN")
    pdac = process_folder(SOURCE_ROOT / "PDAC_mod" / "Full_Def_Files", 1, "PDAC")
    all_cells = pd.concat([ipmn, pdac], ignore_index=True)
    all_cells.to_csv(DATA / "PANC_cells_rephenotyped_with_audit.csv", index=False)
    audit = all_cells.groupby(["pathology_name", "type", "assignment_reason"], as_index=False).size()
    audit.to_csv(OUT / "pancreatic_rephenotyping_audit.csv", index=False)
    valid = all_cells.loc[all_cells["type"] != "Ignore/other"].copy()
    valid.to_csv(DATA / "PANC_cells_base_types.csv", index=False)
    pair_table = build_pair_table(valid, radius=30.0)
    pair_table.to_csv(OUT / "pancreatic_corrected_pair_table.csv", index=False)
    results = decompose_pair_table(
        pair_table, n_boot=999, cluster_column="patient",
        min_observations_per_group=10, fdr_method="fdr_by", **LEGACY_INFERENCE,
    )
    results.to_csv(OUT / "pancreatic_corrected_decomposition.csv", index=False)
    restricted = decompose_pair_table(
        pair_table, n_boot=999, cluster_column="patient", min_cells_per_type=10,
        min_observations_per_group=10, fdr_method="fdr_by", **LEGACY_INFERENCE,
    )
    restricted.to_csv(OUT / "pancreatic_corrected_min10_sensitivity.csv", index=False)
    print(audit.to_string(index=False))
    print("\nCorrected decomposition:\n", results.to_string(index=False))


if __name__ == "__main__":
    main()
