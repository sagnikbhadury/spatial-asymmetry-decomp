# CRC lead pair (B cells -- CD163+ macrophages) linked to overall survival (2026-11-20)

Script: `analysis/run_crc_clinical_linkage.py` (imports `survival_table`, `forest` and
`reverse_km_median` from `run_pdac_clinical_linkage.py`; same design as the PDAC analysis).
Inputs: `legacy_results/CRC_sensitivity_analysis/threshold_30um/decomposition_data.csv` (131 images
of the lead pair, the manuscript's CRC table; refit reproduces c' = -8.37) and the public TCIA
annotation `Data for Analysis/CRC_data_cleaned_corrected/clinical_tcia/CRC_patient_clinical_tcia.csv`
(doi 10.7937/TCIA.2020.FQN0-0326, CC BY 4.0; join `patient` = `patient_num`).

Cohort: 35 patients, 17 deaths, median follow-up 70 months (reverse KM); all node positive
(11 N2, 24 N1); 8 stage IV; no preoperative therapy. CLR vs DII log-rank p = 0.002.
Outcome model: bA = +8.2 (B cells), bB = -15.1 (CD163+); high compositional score = more B cells
relative to macrophages. Adjustment: N2 vs N1 (Gunderson et al. 2010 J Clin Oncol 28:264).

## Results (unadjusted Wald p, as in the PDAC analysis)
- Signed asymmetry HR 0.41/SD (0.25-0.69, p < 0.001); 0.44 adjusted for N (p = 0.001).
- Compositional score 0.37 (0.19-0.71, p = 0.003); 0.36 adjusted (p = 0.003).
- Organization score 0.56 (p = 0.024) alone; joint model: compositional 0.44 (p = 0.013),
  organization 0.69 (p = 0.15). Same pattern as PDAC.
- B cells covered by CD163+ 2.21 (p = 0.003); symmetric coverage 1.84 (p = 0.042);
  CD163+ count 1.87 adjusted for N (p = 0.038).
- Adjusted for CLR/DII group (stricter test; group is the exposure and prognostic):
  asymmetry 0.52 (p = 0.030) and B-covered-by-CD163 1.79 (p = 0.046) hold; compositional 0.54
  (p = 0.13) and organization 0.61 (p = 0.071) do not. Compositional score vs DII r = -0.55.
- Stage III only (27 pts, 12 deaths): asymmetry 0.33, compositional 0.32 (both p <= 0.002, adj N).
  Cores with >= 10 cells each (33, 16): 0.33 (p = 0.001), 0.35 (p = 0.003).
- PH (Schoenfeld-rank) p > 0.2 for every primary model.

Manuscript: CRC section "Survival" + sensitivity paragraph, Table 6 (tab:crcos), Figure 7 (fig:crcos);
methods Section 4.7 now covers both cohorts.
