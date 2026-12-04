# asymmetry-decomp

Directional coverage, signed asymmetry and a parallel-mediator decomposition
that separates an abundance-mediated (compositional) pathway from an
organization-associated pathway in multiplexed tissue images.

For two cell types A and B in an image, the package computes the directional
coverages C_{A|B} (percentage of A cells with at least one B cell within a
radius) and C_{B|A}, the signed asymmetry Y = C_{B|A} - C_{A|B}, and the
symmetric coverage S = (C_{A|B} + C_{B|A}) / 2. A two-group contrast in any
of these outcomes is then decomposed with the two log counts as parallel
mediators,

    c = (alpha_A beta_A + alpha_B beta_B) + c',

where the product term is the part of the contrast carried by the change in
counts and c' is the contrast remaining at fixed counts. Inference is at the
patient level: CR1 cluster-robust standard errors with a t_{G-1} reference
(G patients) for c and c', a patient bootstrap for the product term, and
Benjamini--Yekutieli control across cell-type pairs.

The method and its validation are described in Bhadury, Frankel and Rao,
*A mediation framework separates compositional and organizational pathways in
directional cellular proximity* (2026, in preparation). This repository holds
the package, the scripts that produce every number and figure in that
manuscript, and the saved result tables.

## Contents

```
asymmetry_decomp/   the package
  core.py           metrics, pair tables, the decomposition and BY q-values
  inference.py      mediator paths, specification sensitivity, directional
                    decompositions, abundance family, clustered simulation
  interaction.py    abundance-free cross-J interaction indices (exploratory)
  benchmark.py      composition-aware comparison scores on a radius graph
  simulation.py     the original two-group point-process simulation
  cli.py            command line
analysis/           scripts that reproduce the manuscript (see analysis/README.md)
tests/              unit tests (pytest)
revision_outputs/   saved result tables and figures from the manuscript runs
legacy_results/     CRC per-image pair tables at 10 to 50 units (public cohort)
data/               input location; no cell tables are distributed (see data/README.md)
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/sagnikbhadury/spatial-asymmetry-decomp.git
cd spatial-asymmetry-decomp
pip install -e .                      # package and command line only
pip install -e ".[figures,dev]"       # plus matplotlib/seaborn and pytest
pytest                                # 25 tests, about a minute
```

## Input format

One CSV with one row per segmented cell and these columns:

| Column | Meaning |
|---|---|
| `pathology` | the two-group label (any two values; the smaller sorted value is coded 0, the larger 1, and contrasts are group 1 minus group 0) |
| `patient` | patient identifier; images from one patient are resampled together and form one cluster |
| `img` | image identifier |
| `X`, `Y` | cell centroid coordinates, in the same units as the radius |
| `type` | cell-type label; marker-expression states should not be listed as separate types alongside their parent lineage |

Extra columns are ignored. Rows with a missing value in any required column
are dropped.

## Quick start: command line

```bash
asymmetry-decomp analyze --cells data/IPMN1_PDAC2_data_cleaned.csv --out results/panc
```

This computes the four outcomes for every image and unordered pair at a
30-unit radius, decomposes the signed asymmetry and the symmetric coverage
for every pair with at least 10 images per group, with 999 patient bootstrap
resamples, and writes:

| File | Content |
|---|---|
| `pair_tables.csv` | one row per image and pair: counts, log counts, C_{A|B}, C_{B|A}, signed asymmetry, symmetric coverage |
| `decomposition_signed_asymmetry.csv` | per pair: total contrast with Wald t interval and BY q; abundance-mediated pathway (plug-in product, bootstrap interval and p, and its two parts) with q; organization-associated pathway with Wald t interval and q; proportion through abundance; suppression and degenerate flags; reconstruction error (zero by construction) |
| `decomposition_symmetric_coverage.csv` | the same for the symmetric coverage |
| `settings.json` | every rule used, the group coding, the bootstrap p-value floor, and the pair counts |

Every rule is a flag (`asymmetry-decomp analyze --help`): `--radius`,
`--min-cells-each`, `--min-images-per-group`, `--bootstraps`, `--pairs`,
`--seed`. For one pair the checks the manuscript reports are

```bash
asymmetry-decomp inspect --pair-table results/panc/pair_tables.csv \
    --pair "CD4 T cell × CD8 T cell" --out results/panc/cd4_cd8
```

which writes the mediator path coefficients, the group-wise mediator
distributions, the specification sensitivity of the organization-associated
remainder (linear, quadratic log counts, log-count difference, exposure x
mediator interaction with natural direct and indirect effects, minimum-count
subset) and the decomposition of each directional coverage.

## Quick start: Python

```python
import pandas as pd
from asymmetry_decomp import build_pair_table, decompose_pair_table, encode_pathology
from asymmetry_decomp.inference import mediator_paths, specification_sensitivity, directional

cells = encode_pathology(pd.read_csv("data/IPMN1_PDAC2_data_cleaned.csv"))
table = build_pair_table(cells, radius=30.0)             # one row per image and pair
results = decompose_pair_table(table, n_boot=999)        # every pair, BY q-values by family
print(results[["cell_pair", "total_effect", "total_q_by", "abundance_component",
               "abundance_q_by", "abundance_adjusted_residual", "residual_q_by"]])

pair = table[table.cell_pair == "CD4 T cell × CD8 T cell"]
paths = mediator_paths(pair)                              # alpha_A, alpha_B, beta_A, beta_B, c', c
spec = pd.DataFrame(specification_sensitivity(pair, "CD4-CD8", seed=1))
dirs = pd.DataFrame(directional(pair, "CD4-CD8", seed=1))
```

`asymmetry_metrics(coords_a, coords_b, radius)` returns the four outcomes for
one image from two coordinate arrays.

## What the numbers mean

- `coverage_a_by_b` is the percentage of A cells with a B cell within the
  radius; `coverage_b_by_a` reverses the roles. `asymmetry_signed` is
  `coverage_b_by_a - coverage_a_by_b`: positive when B cells are more often
  near an A cell than A cells are near a B cell. `coverage_symmetric` is their
  mean; two patterns can share a zero asymmetry with very different mixing.
- `total_effect` is the group-1-minus-group-0 difference in the outcome from a
  patient-cluster-robust linear fit. `abundance_component` is
  `alpha_A beta_A + alpha_B beta_B` through `log(n_A + 1)` and `log(n_B + 1)`
  (`abundance_component_a` and `_b` are the two parts); `adjusted_residual`
  (column `abundance_adjusted_residual`) is the group coefficient at fixed
  counts. They sum to `total_effect` exactly.
- `proportion_abundance` is `abundance_component / total_effect`; when the two
  pathways have opposite signs (`suppression = True`) it is negative or above
  one and the pathways should be read instead.
- Three q-value families (`total_q_by`, `abundance_q_by`, `residual_q_by`) are
  corrected separately with Benjamini--Yekutieli. `degenerate = True` marks a
  pair whose outcome is identically zero in every image (zero standard error,
  p = 0); such pairs carry no evidence and are left out of the families.
- The two-sided bootstrap p-value cannot fall below 2 / (B + 1): 0.002 at
  B = 999. Use `--bootstraps 9999` when q-values near that floor matter.

What the numbers do not mean: the organization-associated pathway is a
regression remainder. It is the part of the contrast not explained by a
linear model in the two log counts, so it includes spatial reorganization but
also omitted variables, selection and model error, and its value depends on
the mediator specification. `specification_sensitivity` shows how much; in
the pancreatic application of the manuscript the remainder is negative under
every specification but its evidence ranges from p = 0.0006 to p = 0.22. The
compositional pathway is the robust part of that result. The decomposition is
mediation evidence under stated assumptions (no unmeasured confounding of the
mediator--outcome relation, linearity, no exposure--mediator interaction),
not a causal result on its own.

## Sensitivity analyses

The radius is part of the estimand. Rerun with `--radius 10 20 30 40 50` in
turn and report whether the sign and the q-value of the primary contrast
persist; degenerate pairs appear at short radii and must be excluded before
correction (the CLI does this). The minimum-count subset (`--min-cells-each
10`) and the two directional coverages (`inspect`) are the other checks the
manuscript reports.

## Reproducing the manuscript

`analysis/README.md` lists the scripts in order with what each writes. The
simulations need no data; the CRC analyses read the per-image pair tables in
`legacy_results/` (public cohort); the pancreatic analyses need the pancreatic
cell table in `data/`. The clustered simulation (patient random effect, two
images per patient, patient-clustered inference; 100 replicates per
scenario) gives these detection rates at p < 0.05 for the signed asymmetry:

| Scenario | Total | Abundance pathway | Organization pathway |
|---|---|---|---|
| Null | 0.05 | 0.04 | 0.03 |
| Composition only | 1.00 | 0.98 | 0.11 |
| Directional organization | 1.00 | 0.03 | 1.00 |
| Symmetric co-localization | 0.07 | 0.02 | 0.08 |
| Mixed | 1.00 | 0.41 | 1.00 |

The organization pathway holds its level under the null and under a pure
count change, and detects directional organization; the symmetric
co-localization scenario changes the symmetric coverage (detected in every
replicate) but not the signed asymmetry, by design.

## Citation

See `CITATION.cff`.

## License

MIT; see `LICENSE`.
