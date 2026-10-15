"""Ground-truth point-process simulations for method validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import asymmetry_metrics, fit_pair_decomposition


SCENARIOS = {
    "null": "No group difference",
    "composition_only": "Counts change; locations remain independent",
    "directional_architecture": "B cells cluster around a subset of A cells",
    "symmetric_colocalization": "A--B mixing increases symmetrically",
    "mixed": "Counts and directional clustering both change",
}


def _clip(points: np.ndarray, side: float) -> np.ndarray:
    return np.clip(points, 0.0, side)


def simulate_image(
    rng: np.random.Generator,
    group: int,
    scenario: str,
    side: float = 500.0,
    radius: float = 30.0,
) -> dict:
    """Simulate one two-type spatial point pattern with known intervention."""
    composition = scenario in {"composition_only", "mixed"} and group == 1
    directional = scenario in {"directional_architecture", "mixed"} and group == 1
    symmetric = scenario == "symmetric_colocalization" and group == 1
    mean_a, mean_b = ((190, 70) if composition else (120, 120))
    na = max(20, int(rng.poisson(mean_a)))
    # Exact equal counts make the symmetric-co-localization counterexample
    # identifiable: signed asymmetry should remain near zero while symmetric
    # coverage changes strongly.
    nb = na if scenario == "symmetric_colocalization" else max(20, int(rng.poisson(mean_b)))
    a = rng.uniform(0, side, size=(na, 2))
    if directional:
        anchors = rng.choice(na, size=max(3, na // 10), replace=False)
        chosen = rng.choice(anchors, size=nb, replace=True)
        b = _clip(a[chosen] + rng.normal(0, radius / 5, size=(nb, 2)), side)
    elif symmetric:
        chosen = rng.choice(na, size=nb, replace=(nb > na))
        b = _clip(a[chosen] + rng.normal(0, radius / 5, size=(nb, 2)), side)
    else:
        b = rng.uniform(0, side, size=(nb, 2))
    metrics = asymmetry_metrics(a, b, radius)
    return {
        "pathology": group, "count_a": na, "count_b": nb,
        "log_count_a": np.log1p(na), "log_count_b": np.log1p(nb),
        **metrics,
    }


def simulate_dataset(
    scenario: str,
    n_images_per_group: int = 20,
    radius: float = 30.0,
    seed: int = 1,
) -> pd.DataFrame:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    rng = np.random.default_rng(seed)
    rows = []
    for group in (0, 1):
        for image in range(n_images_per_group):
            row = simulate_image(rng, group, scenario, radius=radius)
            row.update(patient=f"g{group}_p{image // 2}", img=f"g{group}_i{image}")
            rows.append(row)
    return pd.DataFrame(rows)


def run_simulation_study(
    n_replicates: int = 100,
    n_images_per_group: int = 20,
    n_boot: int = 199,
    radius: float = 30.0,
    seed: int = 20260811,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate recovery and expose the signed-asymmetry blind spot."""
    rng = np.random.default_rng(seed)
    rows = []
    for scenario in SCENARIOS:
        for replicate in range(n_replicates):
            data_seed = int(rng.integers(1, 2**31 - 1))
            data = simulate_dataset(scenario, n_images_per_group, radius, data_seed)
            for outcome in ("asymmetry_signed", "coverage_symmetric"):
                result = fit_pair_decomposition(
                    data, outcome=outcome, n_boot=n_boot,
                    cluster_column=None,
                    seed=int(rng.integers(1, 2**31 - 1)),
                )
                rows.append({
                    "scenario": scenario, "replicate": replicate,
                    "outcome": outcome, **result,
                })
    detailed = pd.DataFrame(rows)
    detailed["abundance_detected"] = detailed["abundance_p"] < 0.05
    detailed["residual_detected"] = detailed["residual_p"] < 0.05
    summary = detailed.groupby(["scenario", "outcome"], as_index=False).agg(
        abundance_detection_rate=("abundance_detected", "mean"),
        residual_detection_rate=("residual_detected", "mean"),
        median_total_effect=("total_effect", "median"),
        median_abundance_component=("abundance_component", "median"),
        median_residual=("abundance_adjusted_residual", "median"),
    )
    return detailed, summary
