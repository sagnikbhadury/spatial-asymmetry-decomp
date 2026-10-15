"""Ground-truth comparison: coverage outcome vs interaction-index outcome.

Both metric families are computed on the *same* simulated point patterns, so
the comparison is paired and any difference in operating characteristics is
attributable to the outcome definition alone.

The decisive cell is the ``composition_only`` scenario.  There the two
populations are placed independently and only their counts differ between
groups, so the true organization effect is exactly zero.  A correctly
specified abundance adjustment must return the nominal 5% rejection rate for
the organization arm; the manuscript's current linear-in-log-count model
returns 9%.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from asymmetry_decomp.core import asymmetry_metrics, fit_pair_decomposition
from asymmetry_decomp.interaction import _test_grid, directional_interaction

# The saved tables used a normal Wald reference and the bootstrap-mean abundance estimate; the
# package defaults are now t_{G-1} and plug-in, so the options are passed explicitly here.
LEGACY_INFERENCE = dict(reference="normal", abundance_estimate="bootstrap_mean")
OUT = PROJECT / "revision_outputs"
OUT.mkdir(exist_ok=True)

SIDE = 500.0
RADIUS = 30.0
WINDOW = (0.0, SIDE, 0.0, SIDE)

SCENARIOS = {
    "null": "No group difference",
    "composition_only": "Counts change; locations independent",
    "directional_architecture": "B clusters around a subset of A",
    "symmetric_colocalization": "A--B mixing increases, counts equal",
    "mixed": "Counts and directional clustering both change",
}

#: Outcomes compared.  The first two are the manuscript's; the rest are the
#: abundance-free interaction indices.
OUTCOMES = [
    "asymmetry_signed",
    "coverage_symmetric",
    "colocalization_pois",
    "colocalization_emp",
    "imbalance_emp",
]


def simulate_pattern(rng: np.random.Generator, group: int, scenario: str):
    """Generate one two-type pattern; mirrors asymmetry_decomp.simulation."""
    composition = scenario in {"composition_only", "mixed"} and group == 1
    directional = scenario in {"directional_architecture", "mixed"} and group == 1
    symmetric = scenario == "symmetric_colocalization" and group == 1

    mean_a, mean_b = ((190, 70) if composition else (120, 120))
    na = max(20, int(rng.poisson(mean_a)))
    nb = na if scenario == "symmetric_colocalization" else max(20, int(rng.poisson(mean_b)))

    a = rng.uniform(0, SIDE, size=(na, 2))
    if directional:
        anchors = rng.choice(na, size=max(3, na // 10), replace=False)
        chosen = rng.choice(anchors, size=nb, replace=True)
        b = np.clip(a[chosen] + rng.normal(0, RADIUS / 5, size=(nb, 2)), 0.0, SIDE)
    elif symmetric:
        chosen = rng.choice(na, size=nb, replace=(nb > na))
        b = np.clip(a[chosen] + rng.normal(0, RADIUS / 5, size=(nb, 2)), 0.0, SIDE)
    else:
        b = rng.uniform(0, SIDE, size=(nb, 2))
    return a, b


def simulate_dataset(scenario: str, n_images_per_group: int, seed: int,
                     grid: np.ndarray) -> pd.DataFrame:
    """One replicate dataset carrying both metric families per image."""
    rng = np.random.default_rng(seed)
    rows = []
    for group in (0, 1):
        for image in range(n_images_per_group):
            a, b = simulate_pattern(rng, group, scenario)
            row = {
                "pathology": group,
                "count_a": len(a), "count_b": len(b),
                "log_count_a": np.log1p(len(a)), "log_count_b": np.log1p(len(b)),
                "patient": f"g{group}_p{image // 2}", "img": f"g{group}_i{image}",
            }
            row.update(asymmetry_metrics(a, b, RADIUS))
            row.update(directional_interaction(a, b, WINDOW, RADIUS, grid=grid))
            rows.append(row)
    return pd.DataFrame(rows)


def run(n_replicates: int = 100, n_images_per_group: int = 20,
        n_boot: int = 199, seed: int = 20260811) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    grid = _test_grid(WINDOW, RADIUS)
    rows = []
    for scenario in SCENARIOS:
        print(f"  {scenario} ...", flush=True)
        for replicate in range(n_replicates):
            data = simulate_dataset(
                scenario, n_images_per_group, int(rng.integers(1, 2**31 - 1)), grid
            )
            for outcome in OUTCOMES:
                # Individual images may fail the interaction support rule.
                # Drop only those images, exactly as the applied analysis
                # does, rather than discarding the whole replicate -- the
                # support rule fires more often in the high-abundance group,
                # so dropping replicates would itself be informative dropout.
                block = data.dropna(subset=[outcome])
                per_group = block["pathology"].value_counts()
                if len(per_group) != 2 or per_group.min() < 10:
                    continue
                try:
                    result = fit_pair_decomposition(
                        block, outcome=outcome, n_boot=n_boot, cluster_column=None,
                        seed=int(rng.integers(1, 2**31 - 1)), **LEGACY_INFERENCE,
                    )
                except (ValueError, np.linalg.LinAlgError):
                    continue
                rows.append({"scenario": scenario, "replicate": replicate,
                             "outcome": outcome,
                             "n_dropped": int(len(data) - len(block)), **result})

    detailed = pd.DataFrame(rows)
    detailed["abundance_detected"] = detailed["abundance_p"] < 0.05
    detailed["residual_detected"] = detailed["residual_p"] < 0.05
    detailed["total_detected"] = detailed["total_p"] < 0.05
    summary = detailed.groupby(["outcome", "scenario"], as_index=False).agg(
        n=("replicate", "size"),
        mean_images_used=("n_obs", "mean"),
        mean_images_dropped=("n_dropped", "mean"),
        total_detection=("total_detected", "mean"),
        abundance_detection=("abundance_detected", "mean"),
        organization_detection=("residual_detected", "mean"),
        median_total=("total_effect", "median"),
        median_abundance=("abundance_component", "median"),
        median_organization=("abundance_adjusted_residual", "median"),
    )
    return detailed, summary


def main() -> None:
    print("Running paired ground-truth simulation (coverage vs interaction)...")
    detailed, summary = run()
    detailed.to_csv(OUT / "interaction_simulation_replicates.csv", index=False)
    summary.to_csv(OUT / "interaction_simulation_summary.csv", index=False)

    order = {s: i for i, s in enumerate(SCENARIOS)}
    summary = summary.sort_values(
        ["outcome", "scenario"], key=lambda s: s.map(order) if s.name == "scenario" else s
    )
    pd.set_option("display.width", 200)
    print("\n=== Detection rates by outcome and scenario ===")
    print(summary.round(3).to_string(index=False))

    print("\n=== Decisive comparison: organization arm under composition_only ===")
    print("(true organization effect is exactly zero; nominal rate is 0.05)")
    key = summary[summary.scenario == "composition_only"][
        ["outcome", "organization_detection"]
    ]
    print(key.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
