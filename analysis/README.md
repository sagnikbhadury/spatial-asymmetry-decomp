# Analysis scripts

These scripts reproduce every number and figure in the manuscript. All paths
are relative to the repository root; run them from there with the project
Python environment (`pip install -e ".[figures]"`).

Two inference settings appear. The scripts dated 2026-08-11 (steps 1 to 5)
were run with a normal Wald reference and the bootstrap-mean abundance
estimate, and they pass those options explicitly (`LEGACY_INFERENCE`) so
their saved tables stay reproducible. The manuscript's primary inference
(CR1 patient-clustered standard errors with a t_{G-1} reference, plug-in
product terms, degenerate pairs excluded before correction, B = 9,999 for the
abundance family) is the package default and is what steps 6 to 9 use; the
tables those steps write are the ones the manuscript reports.

| Order | Script | What it produces |
|---|---|---|
| 1 | `preprocess_pancreatic.py` | Rebuilds the pancreatic cell table as one row per cell with one lineage label (`data/PANC_cells_base_types.csv`), the 30-unit pair table and the corrected decomposition (`revision_outputs/pancreatic_corrected_{decomposition,min10_sensitivity}.csv`, rephenotyping audit). Needs the source phenotype exports (environment variable `PANC_SOURCE_ROOT`). |
| 2 | `run_revision_analyses.py` | The original simulation (`simulation_{replicate_results,summary}.csv`), the CRC decomposition of all pairs at 30 units with the legacy inference (`crc_all_pairs_revised.csv`, `crc_min10_sensitivity.csv`, `crc_symmetric_coverage.csv`), the pancreatic sparsity audit, and the composition-aware CRC benchmark (`crc_method_benchmark.csv`). Needs the CRC cell table for the benchmark. |
| 3 | `run_radius_sensitivity_revised.py` | CRC decomposition at 10, 20, 30, 40 and 50 units from the legacy pair tables (`crc_radius_{10..50}um_revised.csv`, `crc_radius_sensitivity_revised.csv`), legacy inference. |
| 4 | `run_pancreatic_extension.py` | Pancreatic pair support, pair tables and decompositions at 10 to 50 units (`pancreatic_radius_sensitivity.csv`) and the pancreatic benchmark (`pancreatic_method_benchmark.csv`). Needs `data/PANC_cells_base_types.csv`. |
| 5 | `run_interaction_data.py`, `run_interaction_joint_test.py`, `run_interaction_radius_scan.py`, `run_interaction_simulation.py`, `run_envelope_maxt.py` | Exploratory abundance-free interaction indices (cross-J on the log scale), their joint test, radius scan, simulation and a global-envelope max-T procedure (`*interaction*.csv`, `envelope_maxt_results.csv`). Not reported in the manuscript. |
| 6 | `run_mediator_paths.py` | Path coefficients alpha_A, alpha_B, beta_A, beta_B, c' and c with cluster-robust SEs and t_{G-1} p-values, plug-in products, bootstrap intervals for the pathways and the ratio abundance / total, and group-wise mediator summaries, for the two headline pairs (`mediator_paths.csv`, `mediator_distribution.csv`). |
| 7 | `run_review_analyses.py [A B C D E]` | A: specification sensitivity of the organization-associated remainder (`review_specification_sensitivity.csv`); B: abundance family with B = 9,999 (`review_abundance_B9999_{crc,panc}.csv`; `Bcrc` and `Bpanc` select one cohort; the CRC stage takes about an hour); C: directional decompositions (`review_directional_decomposition.csv`); D: clustered simulation (`review_clustered_simulation_{replicates,summary}.csv`); E: mediator overlap figure. |
| 8 | `make_review_figures.py` | The manuscript figures (`revision_outputs/review_figures/fig_*.png`): spatial fields, raw terms (main and appendix), CRC forest plot, radius sensitivity. Needs both cell tables for the spatial-fields figure. |
| 9 | `recompute_t_reference.py` | From the saved CRC tables: the primary CRC table under the t_{G-1} reference (`review_crc_primary_t_reference.csv`; no pair passes BY) and the radius table with degenerate zero-variance pairs excluded before correction (`crc_radius_sensitivity_nondegenerate_q.csv`). Prints the discovery counts by radius under both references. |
| 10 | `make_revision_figures.py` | The 2026-08-11 figure set (superseded by step 8 except `figure_1_metric_definition.png`). |
| 11 | `save_t_reference_tables.py` | Writes the t_{G-1}-reference p- and q-values the manuscript prints for the radius, minimum-count, symmetric-coverage and pancreatic-radius analyses (`t_reference_*.csv`). Reads saved tables only. |
| 12 | `run_pdac_clinical_linkage.py` | Pancreatic CD4-CD8 pathway scores linked to overall survival and to nodal status within PDAC (`revision_outputs/pdac_clinical/`). Needs the pancreatic pair table and the PDAC clinical metadata (environment variable `PDAC_METADATA`), neither distributed; patient-level tables are not committed. |
| 13 | `run_crc_clinical_linkage.py` | The same for the CRC lead pair, B cells with CD163+ macrophages, using the public TCIA clinical annotation of Schurch et al. 2020 (environment variable `CRC_CLINICAL`; `revision_outputs/crc_clinical/`). Imports helpers from step 12. |

Steps 2 (simulation part), 5 (simulation) and 7D need no data. Steps 3, 6,
7A to 7C and 8 (except the spatial fields) read the CRC per-image tables in
`legacy_results/` and the pancreatic pair table, which is not distributed;
see `data/README.md`.
