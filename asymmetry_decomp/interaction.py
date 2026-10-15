"""Abundance-free directional interaction estimators.

The coverage statistic used in :mod:`spatial_decomp.core` is exactly the
cross-type nearest-neighbour distribution function

    C_{A|B}(d) / 100 = G_AB(d),

the probability that the nearest type-B cell to a typical type-A cell lies
within ``d``.  Its dependence on the abundance of B is therefore known in
closed form rather than something to be estimated: under an independent
Poisson reference the void probability is ``exp(-lambda_B * pi * d^2)``.

This module replaces the regression-mediator treatment of abundance with an
analytic reference, giving a statistic whose null value is known:

    log J_AB(d) = log( 1 - G_AB(d) ) - log( 1 - F_B(d) )

where ``F_B`` is the empty-space function of the B pattern.  ``J_AB == 1``
(so ``log J_AB == 0``) whenever the A and B sub-processes are independent,
irrespective of the intensity of B *and* of B's own clustering
(van Lieshout & Baddeley, Scand. J. Statist. 26:511-532, 1999).

Two references are computed:

``log_j_pois``
    ``1 - F_B`` replaced by the Poisson void probability.  Removes the
    abundance coupling exactly but not B's own clustering.

``log_j_emp``
    ``1 - F_B`` estimated from the observed B pattern on a grid of test
    points.  This is the cross J-function; it removes both.

All estimators use border correction (the reduced-sample estimator): only
points at distance >= d from the window edge contribute a numerator, while
the full pattern is searched for neighbours.  Every disc is then wholly
inside the window, so the Poisson reference is exact and no edge-correction
weights are needed.

Sign convention: ``log J < 0`` means the two types are closer together than
the reference (co-localization); ``log J > 0`` means further apart
(segregation).  ``colocalization`` negates and averages the two directions
so that larger values mean more mixing.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REQUIRED_COLUMNS = {"pathology", "patient", "img", "X", "Y", "type"}

#: A point contributes to a border-corrected numerator only if its whole
#: radius-d disc lies inside the window.  Images retaining fewer eligible
#: points than this are treated as unsupported for that direction.
MIN_ELIGIBLE_POINTS = 5

#: Minimum expected number of *void* points required to report a direction.
#: When the reference type is dense the null void probability approaches
#: zero, nearly every point is covered, and the continuity correction then
#: dominates the log ratio and biases it upward.  Because the required count
#: is computed from the reference void probability -- a function of the other
#: type's intensity only -- this rule does not condition on the observed
#: interaction.  It is the direct analogue of a minimum expected cell count.
MIN_EXPECTED_VOID = 5.0

#: Target number of test points used to estimate the empty-space function.
DEFAULT_TEST_POINTS = 2000


def _eroded_mask(coords: np.ndarray, window: tuple[float, float, float, float],
                 radius: float) -> np.ndarray:
    """Points whose radius-d disc lies entirely inside the window."""
    xmin, xmax, ymin, ymax = window
    return (
        (coords[:, 0] >= xmin + radius) & (coords[:, 0] <= xmax - radius)
        & (coords[:, 1] >= ymin + radius) & (coords[:, 1] <= ymax - radius)
    )


def _test_grid(window: tuple[float, float, float, float], radius: float,
               n_target: int = DEFAULT_TEST_POINTS) -> np.ndarray:
    """Regular grid of test points on the eroded window (deterministic)."""
    xmin, xmax, ymin, ymax = window
    x0, x1 = xmin + radius, xmax - radius
    y0, y1 = ymin + radius, ymax - radius
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 2))
    aspect = (x1 - x0) / (y1 - y0)
    ny = max(2, int(round(np.sqrt(n_target / aspect))))
    nx = max(2, int(round(n_target / ny)))
    gx = np.linspace(x0, x1, nx)
    gy = np.linspace(y0, y1, ny)
    return np.column_stack([g.ravel() for g in np.meshgrid(gx, gy)])


def _void_fraction(distances: np.ndarray, radius: float) -> float:
    """Continuity-corrected fraction of points with no neighbour within d."""
    n = len(distances)
    n_void = int(np.count_nonzero(distances > radius))
    return (n_void + 0.5) / (n + 1.0)


def _empty_space_void(tree: cKDTree, grid: np.ndarray, radius: float) -> float:
    """Estimate ``1 - F(d)`` for one pattern from grid test points."""
    if len(grid) == 0:
        return np.nan
    return _void_fraction(tree.query(grid, k=1)[0], radius)


def directional_interaction(
    coordinates_a: np.ndarray,
    coordinates_b: np.ndarray,
    window: tuple[float, float, float, float],
    radius: float = 30.0,
    grid: np.ndarray | None = None,
    tree_a: cKDTree | None = None,
    tree_b: cKDTree | None = None,
    empty_space_a: float | None = None,
    empty_space_b: float | None = None,
) -> dict[str, float]:
    """Return border-corrected directional interaction indices for one image.

    ``log_j_pois_ab`` compares the observed A-to-B void fraction with the
    Poisson reference implied by the intensity of B; ``log_j_emp_ab``
    compares it with the observed empty-space function of B, giving the
    cross J-function of van Lieshout & Baddeley (1999).
    """
    a = np.asarray(coordinates_a, dtype=float)
    b = np.asarray(coordinates_b, dtype=float)
    keys = (
        "log_j_pois_ab", "log_j_pois_ba", "log_j_emp_ab", "log_j_emp_ba",
        "colocalization_pois", "colocalization_emp",
        "imbalance_pois", "imbalance_emp",
        "n_eligible_a", "n_eligible_b",
    )
    blank = {k: np.nan for k in keys}
    if len(a) == 0 or len(b) == 0:
        return blank

    xmin, xmax, ymin, ymax = window
    area = (xmax - xmin) * (ymax - ymin)
    if area <= 0:
        return blank

    tree_a = tree_a if tree_a is not None else cKDTree(a)
    tree_b = tree_b if tree_b is not None else cKDTree(b)
    grid = grid if grid is not None else _test_grid(window, radius)

    mask_a = _eroded_mask(a, window, radius)
    mask_b = _eroded_mask(b, window, radius)
    n_elig_a = int(mask_a.sum())
    n_elig_b = int(mask_b.sum())
    out = dict(blank, n_eligible_a=n_elig_a, n_eligible_b=n_elig_b)
    if n_elig_a < MIN_ELIGIBLE_POINTS or n_elig_b < MIN_ELIGIBLE_POINTS:
        return out

    # Observed void fractions: 1 - G_AB(d) and 1 - G_BA(d).
    void_ab = _void_fraction(tree_b.query(a[mask_a], k=1)[0], radius)
    void_ba = _void_fraction(tree_a.query(b[mask_b], k=1)[0], radius)

    # Poisson reference: the void probability at the observed intensity.
    disc = np.pi * radius ** 2
    void_pois_b = float(np.exp(-len(b) / area * disc))
    void_pois_a = float(np.exp(-len(a) / area * disc))

    # Empirical reference: the observed empty-space function of each pattern.
    ref_b = empty_space_b if empty_space_b is not None else _empty_space_void(tree_b, grid, radius)
    ref_a = empty_space_a if empty_space_a is not None else _empty_space_void(tree_a, grid, radius)

    # Support rule: the reference void probability must imply enough void
    # points for the log ratio to be stable in each direction separately.
    ok_ab_pois = n_elig_a * void_pois_b >= MIN_EXPECTED_VOID
    ok_ba_pois = n_elig_b * void_pois_a >= MIN_EXPECTED_VOID
    if ok_ab_pois:
        out["log_j_pois_ab"] = float(np.log(void_ab) - np.log(void_pois_b))
    if ok_ba_pois:
        out["log_j_pois_ba"] = float(np.log(void_ba) - np.log(void_pois_a))

    if np.isfinite(ref_b) and ref_b > 0 and n_elig_a * ref_b >= MIN_EXPECTED_VOID:
        out["log_j_emp_ab"] = float(np.log(void_ab) - np.log(ref_b))
    if np.isfinite(ref_a) and ref_a > 0 and n_elig_b * ref_a >= MIN_EXPECTED_VOID:
        out["log_j_emp_ba"] = float(np.log(void_ba) - np.log(ref_a))

    for tag in ("pois", "emp"):
        ab, ba = out[f"log_j_{tag}_ab"], out[f"log_j_{tag}_ba"]
        # Negated so that larger = more co-localized, matching the reading
        # direction of the coverage statistic it replaces.
        out[f"colocalization_{tag}"] = -0.5 * (ab + ba)
        # Signed to match asymmetry_signed = coverage_b_by_a - coverage_a_by_b.
        out[f"imbalance_{tag}"] = ab - ba
    return out


def build_interaction_table(
    cells: pd.DataFrame,
    radius: float = 30.0,
    observation_columns: Iterable[str] = ("patient", "img"),
    n_test_points: int = DEFAULT_TEST_POINTS,
) -> pd.DataFrame:
    """One row per image and unordered pair, with interaction indices.

    The observation window for each image is the bounding box of all its
    cells, so intensities are on the same coordinate scale as ``radius``.
    """
    missing = REQUIRED_COLUMNS.difference(cells.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = cells.dropna(subset=["type", "X", "Y"]).copy()
    obs_cols = list(observation_columns)
    records: list[dict] = []

    for keys, image in df.groupby(obs_cols, sort=False, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        meta = dict(zip(obs_cols, keys))
        pathology_values = image["pathology"].dropna().unique()
        if len(pathology_values) != 1:
            raise ValueError(f"Observation {keys!r} has multiple pathology values")
        meta["pathology"] = pathology_values[0]
        meta["obs_id"] = "::".join(map(str, keys))

        xy = image[["X", "Y"]].to_numpy(float)
        window = (xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max())
        meta["window_area"] = (window[1] - window[0]) * (window[3] - window[2])
        grid = _test_grid(window, radius, n_test_points)

        groups = {
            str(label): block[["X", "Y"]].to_numpy(float)
            for label, block in image.groupby("type", observed=True)
        }
        # The empty-space function depends only on the type and image, so it
        # is estimated once and reused across every pair containing it.
        trees = {name: cKDTree(pts) for name, pts in groups.items()}
        empty_space = {
            name: _empty_space_void(tree, grid, radius) for name, tree in trees.items()
        }

        for a, b in combinations(sorted(groups), 2):
            metrics = directional_interaction(
                groups[a], groups[b], window, radius, grid=grid,
                tree_a=trees[a], tree_b=trees[b],
                empty_space_a=empty_space[a], empty_space_b=empty_space[b],
            )
            na, nb = len(groups[a]), len(groups[b])
            records.append({
                **meta,
                "cell_a": a, "cell_b": b, "cell_pair": f"{a} × {b}",
                "count_a": na, "count_b": nb,
                "log_count_a": np.log1p(na), "log_count_b": np.log1p(nb),
                "total_cells": len(image),
                **metrics,
            })
    return pd.DataFrame.from_records(records)
