"""Link the CRC lead pair (B cells -- CD163+ macrophages) to overall survival.

The same experiment as ``run_pdac_clinical_linkage.py``, applied to the colorectal
CODEX cohort (35 patients) and the public clinical annotation of the source study
(TCIA deposit of Schurch et al. 2020, doi 10.7937/TCIA.2020.FQN0-0326, CC BY 4.0;
cleaned table ``CRC_patient_clinical_tcia.csv``).

1. Image-level pathway scores from the manuscript outcome model
   Y = g0 + c' X + bA MA + bB MB + e fitted on all 131 lead-pair images (CLR and
   DII, 30-unit radius; A = B cells, B = CD163+ macrophages): compositional score
   bA (MA - mean) + bB (MB - mean), organization score Y - g0 - bA MA - bB MB.
   Patient value = mean over images.
2. Overall survival: Cox PH per SD of each feature (statsmodels PHReg, Efron
   ties), unadjusted and adjusted for nodal category.  Every patient in this
   cohort is node positive (stage III-IV), so the nodal adjustment is N2 against
   N1; the number of involved nodes separates survival within stage III colon
   cancer (Gunderson et al. 2010, J Clin Oncol 28:264).  The two pathway scores
   are also fitted jointly.  p-values are unadjusted Wald values, as in the
   PDAC analysis.
3. Sensitivity: images with at least 10 cells of each type; adjustment for the
   CLR/DII group instead of N (the group is the exposure of the decomposition and
   is itself prognostic: Graham and Appelman 1990; Vayrynen et al. 2014);
   stage III patients only (stage IV removed).

Run from the repository root (set CRC_CLINICAL to the cleaned TCIA table):
    python analysis/run_crc_clinical_linkage.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pdac_clinical_linkage import forest, reverse_km_median, survival_table  # noqa: E402

PAIRS = HERE / "legacy_results" / "CRC_sensitivity_analysis" / "threshold_30um" / "decomposition_data.csv"
CLIN = Path(os.environ.get("CRC_CLINICAL", HERE / "data" / "CRC_patient_clinical_tcia.csv"))
OUT = HERE / "revision_outputs" / "crc_clinical"
PAIR = "B cells × CD163+ macros"

FEATURES = {
    "log_count_b": "log CD163+ macrophage count",
    "log_count_a": "log B cell count",
    "coverage_a_by_b": "B cells covered by CD163+ (%)",
    "coverage_b_by_a": "CD163+ covered by B cells (%)",
    "asymmetry_signed": "Signed asymmetry Y",
    "coverage_symmetric": "Symmetric coverage S",
    "compositional_score": "Compositional score",
    "organization_score": "Organization score",
}


def image_scores() -> pd.DataFrame:
    d = pd.read_csv(PAIRS)
    d = d[d.cell_pair == PAIR].copy()
    codes = {v: i for i, v in enumerate(sorted(d["pathology"].dropna().unique()))}
    d["pathology"] = d["pathology"].map(codes)
    # same column mapping as run_review_analyses.load_crc_pairs
    d["coverage_a_by_b"] = d["b_to_a_pct"]
    d["coverage_b_by_a"] = d["a_to_b_pct"]
    d["coverage_symmetric"] = 0.5 * (d["a_to_b_pct"] + d["b_to_a_pct"])
    d = d.dropna(subset=["asymmetry_signed", "log_count_a", "log_count_b"])
    x = np.column_stack([np.ones(len(d)), d.pathology, d.log_count_a, d.log_count_b])
    g = np.linalg.lstsq(x, d.asymmetry_signed.to_numpy(float), rcond=None)[0]
    ma, mb = d.log_count_a.mean(), d.log_count_b.mean()
    d["compositional_score"] = g[2] * (d.log_count_a - ma) + g[3] * (d.log_count_b - mb)
    d["organization_score"] = d.asymmetry_signed - g[0] - g[2] * d.log_count_a - g[3] * d.log_count_b
    d.attrs["coef"] = dict(zip(["g0", "c_prime", "beta_a", "beta_b"], map(float, g)))
    return d


def clinical() -> pd.DataFrame:
    c = pd.read_csv(CLIN)
    out = pd.DataFrame({"patient": c.patient_num.astype(int)})
    out["os_months"] = c.os_months.astype(float)
    out["died"] = c.os_event.astype(int)
    out["n2"] = c.pN.astype(str).str.strip().str.startswith("2").astype(float)
    out.loc[c.pN.isna(), "n2"] = np.nan
    out["dii"] = (c.group == "DII").astype(int)
    out["stage_iv"] = (c.stage_simple == 4).astype(int)
    out["msi"] = (c.msi_ihc == "MSI").astype(int)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    img = image_scores()
    coef = img.attrs["coef"]
    clin = clinical()
    img = img.merge(clin, on="patient", how="inner")
    img["min10"] = (img.count_a >= 10) & (img.count_b >= 10)
    agg = lambda d: d.groupby("patient").agg(
        n_images=("obs_id", "nunique"), **{f: (f, "mean") for f in FEATURES})
    pat = agg(img).join(clin.set_index("patient"), how="inner").reset_index()
    pat.to_csv(OUT / "crc_clinical_patient_table.csv", index=False)

    surv = [survival_table(pat, "primary", FEATURES, "n2", "N")]
    surv.append(survival_table(pat, "adjusted for CLR/DII group", FEATURES, "dii", "group"))
    surv.append(survival_table(pat[pat.stage_iv == 0], "stage III only", FEATURES, "n2", "N"))
    p10 = agg(img[img.min10]).join(clin.set_index("patient"), how="inner").reset_index()
    surv.append(survival_table(p10, "images with both types >= 10 cells", FEATURES, "n2", "N"))
    surv = pd.concat(surv, ignore_index=True)
    surv.to_csv(OUT / "crc_clinical_os_cox.csv", index=False)

    # how strongly the features differ by group (context for the group adjustment)
    grp = pd.DataFrame([{"feature": FEATURES[f],
                         "corr_with_dii": float(np.corrcoef(pat[f], pat.dii)[0, 1])} for f in FEATURES])
    grp.to_csv(OUT / "crc_clinical_feature_group_correlation.csv", index=False)

    summary = {
        "outcome_model_coefficients_all_images": coef,
        "patients_linked": int(len(pat)), "images_linked": int(img.obs_id.nunique()),
        "deaths": int(pat.died.sum()),
        "median_followup_months_reverse_km": reverse_km_median(pat),
        "n2": int(pat.n2.sum()), "n1": int((pat.n2 == 0).sum()),
        "stage_iv": int(pat.stage_iv.sum()), "dii": int(pat.dii.sum()),
        "patients_min10": int(len(p10)), "deaths_min10": int(p10.died.sum()),
    }
    pd.Series(summary, dtype=object).to_json(OUT / "crc_clinical_summary.json", indent=2)
    forest(surv[surv.analysis == "primary"], FEATURES, OUT / "fig_crc_os_forest.png", "N category")
    print(pd.Series(summary, dtype=object).to_string())


if __name__ == "__main__":
    main()
