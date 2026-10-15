"""Property tests for the abundance-free interaction estimators.

These check the defining property that motivates the statistic: the null
value of the cross J-function does not depend on abundance, and does not
depend on the reference type's own clustering.
"""

import numpy as np
import pytest

from asymmetry_decomp.interaction import (
    _test_grid,
    build_interaction_table,
    directional_interaction,
)

SIDE = 500.0
RADIUS = 30.0
WINDOW = (0.0, SIDE, 0.0, SIDE)
GRID = _test_grid(WINDOW, RADIUS)


def _mean_over_replicates(sampler, key, reps=40, seed=0):
    rng = np.random.default_rng(seed)
    values = [sampler(rng)[key] for _ in range(reps)]
    return float(np.nanmean(values))


def _independent(rng, na, nb):
    a = rng.uniform(0, SIDE, size=(na, 2))
    b = rng.uniform(0, SIDE, size=(nb, 2))
    return directional_interaction(a, b, WINDOW, RADIUS, grid=GRID)


@pytest.mark.parametrize("na,nb", [(120, 120), (190, 70), (300, 90)])
def test_log_j_is_zero_under_independence_regardless_of_abundance(na, nb):
    """The null value must not move when the counts move."""
    mean = _mean_over_replicates(lambda r: _independent(r, na, nb), "log_j_emp_ab")
    assert abs(mean) < 0.08, f"log J drifted to {mean:.4f} at n_a={na}, n_b={nb}"


def test_attraction_gives_negative_log_j():
    def sampler(rng):
        a = rng.uniform(0, SIDE, size=(120, 2))
        idx = rng.choice(120, size=120, replace=True)
        b = np.clip(a[idx] + rng.normal(0, RADIUS / 5, size=(120, 2)), 0, SIDE)
        return directional_interaction(a, b, WINDOW, RADIUS, grid=GRID)

    assert _mean_over_replicates(sampler, "log_j_emp_ab") < -0.5


def test_segregation_gives_positive_log_j():
    def sampler(rng):
        a = rng.uniform([0, 0], [SIDE / 2, SIDE], size=(120, 2))
        b = rng.uniform([SIDE / 2, 0], [SIDE, SIDE], size=(120, 2))
        return directional_interaction(a, b, WINDOW, RADIUS, grid=GRID)

    assert _mean_over_replicates(sampler, "log_j_emp_ab") > 0.3


def test_empirical_reference_survives_clustering_of_the_reference_type():
    """B clustered but independent of A: only the empirical reference is valid.

    The Poisson reference mistakes the reference type's own clustering for
    inter-type segregation.  Real tissue is clustered, so this is the reason
    the empirical empty-space reference is the primary estimator.
    """

    def sampler(rng):
        a = rng.uniform(0, SIDE, size=(120, 2))
        parents = rng.uniform(0, SIDE, size=(6, 2))
        idx = rng.choice(6, size=120, replace=True)
        b = np.clip(parents[idx] + rng.normal(0, 40, size=(120, 2)), 0, SIDE)
        return directional_interaction(a, b, WINDOW, RADIUS, grid=GRID)

    emp = _mean_over_replicates(sampler, "log_j_emp_ab")
    pois = _mean_over_replicates(sampler, "log_j_pois_ab")
    assert abs(emp) < 0.15, f"empirical reference biased to {emp:.4f}"
    assert pois > 0.4, "Poisson reference should be fooled by clustering of B"


def test_unsupported_direction_is_withheld_not_guessed():
    """A dense reference type leaves too few void points to take a log of."""
    rng = np.random.default_rng(3)
    a = rng.uniform(0, SIDE, size=(1500, 2))
    b = rng.uniform(0, SIDE, size=(25, 2))
    out = directional_interaction(a, b, WINDOW, RADIUS, grid=GRID)
    # Every B cell sits near some A cell, so the B-to-A direction is unusable.
    assert np.isnan(out["log_j_emp_ba"])
    assert np.isnan(out["colocalization_emp"])


def test_build_interaction_table_shapes_and_window():
    rng = np.random.default_rng(5)
    rows = []
    for img in range(4):
        for kind in ("A", "B", "C"):
            xy = rng.uniform(0, SIDE, size=(80, 2))
            for x, y in xy:
                rows.append({"pathology": img % 2, "patient": f"p{img // 2}",
                             "img": f"i{img}", "X": x, "Y": y, "type": kind})
    import pandas as pd

    table = build_interaction_table(pd.DataFrame(rows), radius=RADIUS)
    assert len(table) == 4 * 3  # 4 images x C(3,2) pairs
    assert {"log_j_emp_ab", "colocalization_emp", "imbalance_emp"} <= set(table.columns)
    assert (table["window_area"] > 0).all()


def test_missing_required_column_raises():
    import pandas as pd

    with pytest.raises(ValueError, match="Missing required columns"):
        build_interaction_table(pd.DataFrame({"X": [1.0], "Y": [2.0]}))
