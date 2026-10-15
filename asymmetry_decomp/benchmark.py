"""Composition-aware benchmark summaries on a common radius graph.

The Giotto- and Squidpy-aligned scores reproduce their documented label-
permutation logic on a fixed radius graph.  The spicyR-aligned score uses an
image-level localization outcome with count adjustment.  The contextual score
is explicitly an inspired proxy, not a reimplementation of Kontextual, because
the public CRC table lacks parent-compartment annotations required by that
method.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from statsmodels.stats.multitest import multipletests

from .core import _design, _ols_coef_se_p


def _edge_matrix(labels: np.ndarray, edges: np.ndarray, k: int) -> np.ndarray:
    if not len(edges):
        return np.zeros((k, k), dtype=float)
    left, right = labels[edges[:, 0]], labels[edges[:, 1]]
    lo, hi = np.minimum(left, right), np.maximum(left, right)
    matrix = np.bincount(lo * k + hi, minlength=k * k).reshape(k, k).astype(float)
    return matrix


def image_graph_scores(image: pd.DataFrame, radius: float = 30.0,
                       n_permutations: int = 99, seed: int = 1) -> pd.DataFrame:
    """Compute method-aligned scores for every observed cross-type pair."""
    clean = image.dropna(subset=["X", "Y", "type"])
    types = sorted(clean["type"].astype(str).unique())
    mapping = {name: i for i, name in enumerate(types)}
    labels = clean["type"].astype(str).map(mapping).to_numpy(int)
    coords = clean[["X", "Y"]].to_numpy(float)
    edges_set = cKDTree(coords).query_pairs(radius)
    edges = np.asarray(list(edges_set), dtype=int)
    if edges.size == 0:
        edges = np.empty((0, 2), dtype=int)
    k, n, m = len(types), len(labels), len(edges)
    observed = _edge_matrix(labels, edges, k)
    rng = np.random.default_rng(seed)
    perm = np.empty((n_permutations, k, k), dtype=float)
    for i in range(n_permutations):
        perm[i] = _edge_matrix(rng.permutation(labels), edges, k)
    expected = perm.mean(axis=0)
    sd = perm.std(axis=0, ddof=1)
    degrees = np.bincount(edges.ravel(), minlength=n) if m else np.zeros(n)
    stubs = np.bincount(labels, weights=degrees, minlength=k)
    rows = []
    counts = np.bincount(labels, minlength=k)
    for ia, ib in combinations(range(k), 2):
        obs, exp = observed[ia, ib], expected[ia, ib]
        config_exp = stubs[ia] * stubs[ib] / max(2 * m - 1, 1)
        rows.append({
            "cell_a": types[ia], "cell_b": types[ib],
            "cell_pair": f"{types[ia]} × {types[ib]}",
            "count_a": counts[ia], "count_b": counts[ib],
            "giotto_log2_observed_expected": np.log2((obs + 0.5) / (exp + 0.5)),
            "squidpy_permutation_z": (obs - exp) / sd[ia, ib] if sd[ia, ib] > 0 else 0.0,
            "context_conditioned_log2_oe_proxy": np.log2((obs + 0.5) / (config_exp + 0.5)),
            "cross_edges": obs,
        })
    return pd.DataFrame(rows)


def benchmark_dataset(cells: pd.DataFrame, pair_table: pd.DataFrame,
                      radius: float = 30.0, n_permutations: int = 99,
                      seed: int = 123) -> pd.DataFrame:
    """Test group differences for four complementary composition-aware scores."""
    rng = np.random.default_rng(seed)
    graph_rows = []
    for (patient, img), image in cells.groupby(["patient", "img"], sort=False):
        scores = image_graph_scores(
            image, radius, n_permutations,
            int(rng.integers(1, 2**31 - 1)),
        )
        scores["patient"], scores["img"] = patient, img
        scores["obs_id"] = str(patient) + "_" + str(img)
        scores["pathology"] = image["pathology"].iloc[0]
        graph_rows.append(scores)
    graph = pd.concat(graph_rows, ignore_index=True)
    id_columns = ["patient", "pathology", "cell_pair", "count_a", "count_b",
                  "coverage_symmetric"]
    merge_keys = ["patient", "pathology", "cell_pair"]
    if "img" in pair_table:
        id_columns.append("img")
        merge_keys.append("img")
    elif "obs_id" in pair_table:
        id_columns.append("obs_id")
        merge_keys.append("obs_id")
    else:
        raise ValueError("pair_table must contain either 'img' or 'obs_id'")
    spicy = pair_table[id_columns].copy()
    spicy["spicyr_aligned_count_adjusted"] = spicy["coverage_symmetric"]
    merged = graph.merge(
        spicy.drop(columns=["count_a", "count_b"]),
        on=merge_keys, how="inner",
    )
    metrics = [
        "giotto_log2_observed_expected", "squidpy_permutation_z",
        "spicyr_aligned_count_adjusted", "context_conditioned_log2_oe_proxy",
    ]
    rows = []
    for pair, block in merged.groupby("cell_pair"):
        p = block["pathology"].to_numpy(float)
        clusters = block["patient"].to_numpy()
        for metric in metrics:
            y = block[metric].to_numpy(float)
            if metric == "spicyr_aligned_count_adjusted":
                m1 = np.log1p(block["count_a"].to_numpy(float))
                m2 = np.log1p(block["count_b"].to_numpy(float))
                x = _design(p, m1, m2)
            else:
                x = _design(p)
            effect, se, pvalue = _ols_coef_se_p(x, y, clusters=clusters)
            rows.append({"cell_pair": pair, "method": metric,
                         "effect": effect, "se": se, "p": pvalue,
                         "n_images": len(block), "n_patients": block.patient.nunique()})
    results = pd.DataFrame(rows)
    results["q_by"] = np.nan
    for method, index in results.groupby("method").groups.items():
        results.loc[index, "q_by"] = multipletests(
            results.loc[index, "p"], method="fdr_by"
        )[1]
    return results.sort_values(["method", "q_by", "p"]).reset_index(drop=True)
