"""Directional coverage, signed asymmetry and the parallel-mediator decomposition.

For two cell types A and B in one image, ``asymmetry_metrics`` returns the
directional coverages C_{A|B} (percentage of A cells with a B cell within the
radius) and C_{B|A}, the signed asymmetry Y = C_{B|A} - C_{A|B}, and the
symmetric coverage S = (C_{A|B} + C_{B|A}) / 2.  ``build_pair_table`` does this
for every image and unordered pair of a cell table.

``fit_pair_decomposition`` fits the linear parallel-mediator model with the two
log counts M_A = log(n_A + 1) and M_B = log(n_B + 1) as mediators and
decomposes the two-group contrast c in the outcome as

    c = (alpha_A beta_A + alpha_B beta_B) + c'

where the product term is the abundance-mediated (compositional) pathway and
c' is the organization-associated pathway (the group coefficient at fixed
mediators).  Inference is at the patient level: CR1 cluster-robust sandwich
standard errors with a t_{G-1} reference (G = number of patients) for c and
c', and a patient bootstrap for the product term.  The abundance pathway is
reported as the plug-in product, so the identity above holds exactly in every
table.  The two-sided bootstrap p-value has a floor of 2 / (B + 1).

The organization-associated pathway is a regression remainder: it includes
spatial reorganization but also omitted variables, selection and model error,
and its value depends on the mediator specification (see
:mod:`asymmetry_decomp.inference`).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests


REQUIRED_COLUMNS = {"pathology", "patient", "img", "X", "Y", "type"}

METRIC_KEYS = (
    "coverage_a_by_b", "coverage_b_by_a", "asymmetry_signed",
    "asymmetry_absolute", "asymmetry_normalized", "coverage_symmetric",
)


def encode_pathology(cells: pd.DataFrame) -> pd.DataFrame:
    """Code the two-group label as 0/1 (sorted order) and keep the source label.

    Contrasts are group 1 minus group 0.  A table already coded 0/1 is returned
    unchanged apart from the added ``pathology_source`` column.
    """
    out = cells.copy()
    values = sorted(out["pathology"].dropna().unique().tolist())
    if len(values) != 2:
        raise ValueError(f"pathology must have exactly two values, found {values}")
    out["pathology_source"] = out["pathology"]
    out["pathology"] = out["pathology"].map({values[0]: 0, values[1]: 1}).astype(int)
    return out


def asymmetry_metrics(
    coordinates_a: np.ndarray,
    coordinates_b: np.ndarray,
    radius: float = 30.0,
) -> dict[str, float]:
    """Return directional coverage, signed asymmetry, and symmetric coverage.

    ``coverage_a_by_b`` is the percentage of A cells with at least one B cell
    within ``radius``; ``coverage_b_by_a`` reverses the denominator.  Signed
    asymmetry is the latter minus the former.  The symmetric mean is retained
    because equal asymmetry can represent either segregation or symmetric
    mixing.
    """
    a = np.asarray(coordinates_a, dtype=float)
    b = np.asarray(coordinates_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return {k: np.nan for k in METRIC_KEYS}
    ta, tb = cKDTree(a), cKDTree(b)
    a_covered = np.fromiter(
        (len(x) > 0 for x in ta.query_ball_tree(tb, radius)), dtype=bool, count=len(a)
    ).mean()
    b_covered = np.fromiter(
        (len(x) > 0 for x in tb.query_ball_tree(ta, radius)), dtype=bool, count=len(b)
    ).mean()
    ca, cb = 100.0 * a_covered, 100.0 * b_covered
    signed = cb - ca
    denom = ca + cb
    return {
        "coverage_a_by_b": float(ca),
        "coverage_b_by_a": float(cb),
        "asymmetry_signed": float(signed),
        "asymmetry_absolute": float(abs(signed)),
        "asymmetry_normalized": float(signed / denom) if denom else 0.0,
        "coverage_symmetric": float(0.5 * denom),
    }


def build_pair_table(
    cells: pd.DataFrame,
    radius: float = 30.0,
    observation_columns: Iterable[str] = ("patient", "img"),
    pairs: Iterable[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Convert a cell-level table into one row per image and unordered pair.

    ``pairs`` restricts the output to the listed (A, B) pairs; the member that
    sorts first is A, so the sign convention does not depend on the order given.
    """
    missing = REQUIRED_COLUMNS.difference(cells.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = cells.dropna(subset=["type", "X", "Y"]).copy()
    wanted = None if pairs is None else {tuple(sorted((str(a), str(b)))) for a, b in pairs}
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
        total = len(image)
        groups = {
            str(label): block[["X", "Y"]].to_numpy(float)
            for label, block in image.groupby("type", observed=True)
        }
        for a, b in combinations(sorted(groups), 2):
            if wanted is not None and (a, b) not in wanted:
                continue
            metrics = asymmetry_metrics(groups[a], groups[b], radius)
            na, nb = len(groups[a]), len(groups[b])
            records.append({
                **meta,
                "cell_a": a,
                "cell_b": b,
                "cell_pair": f"{a} × {b}",
                "count_a": na,
                "count_b": nb,
                "log_count_a": np.log1p(na),
                "log_count_b": np.log1p(nb),
                "total_cells": total,
                "log_total_cells": np.log1p(total),
                **metrics,
            })
    return pd.DataFrame.from_records(records)


def _design(pathology: np.ndarray, m1: np.ndarray | None = None,
            m2: np.ndarray | None = None) -> np.ndarray:
    cols = [np.ones(len(pathology)), pathology]
    if m1 is not None:
        cols.extend([m1, m2])
    return np.column_stack(cols)


def _ols_coef_se_p(x: np.ndarray, y: np.ndarray, coef: int = 1,
                   clusters: np.ndarray | None = None,
                   reference: str = "normal") -> tuple[float, float, float]:
    """OLS coefficient with HC1 or CR1 patient-clustered sandwich uncertainty.

    ``reference="normal"`` returns the Wald p-value from the standard normal;
    ``reference="t"`` uses t_{G-1} with G clusters (t_{n-k} without clusters),
    which is the reference used for every Wald p-value in the manuscript.
    """
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    bread = np.linalg.pinv(x.T @ x)
    n, k = x.shape
    if clusters is None:
        meat = (x * resid[:, None]).T @ (x * resid[:, None])
        cov = bread @ meat @ bread * n / max(n - k, 1)
        df = max(n - k, 1)
    else:
        unique = pd.unique(clusters)
        score = np.zeros((len(unique), k))
        for i, group in enumerate(unique):
            use = clusters == group
            score[i] = x[use].T @ resid[use]
        meat = score.T @ score
        g = len(unique)
        correction = (g / max(g - 1, 1)) * ((n - 1) / max(n - k, 1))
        cov = correction * bread @ meat @ bread
        df = max(g - 1, 1)
    se = float(np.sqrt(max(cov[coef, coef], 0.0)))
    z = float(beta[coef] / se) if se > 0 else np.inf
    if reference == "t":
        p = float(2.0 * student_t.sf(abs(z), df=df))
    elif reference == "normal":
        p = float(2.0 * norm.sf(abs(z)))
    else:
        raise ValueError("reference must be 't' or 'normal'")
    return float(beta[coef]), se, p


def _effects(d: pd.DataFrame, outcome: str) -> tuple[float, float, float, float, float]:
    """(c', alpha_A beta_A, alpha_B beta_B, abundance pathway, c) by plug-in."""
    p = d["pathology"].to_numpy(float)
    m1 = d["log_count_a"].to_numpy(float)
    m2 = d["log_count_b"].to_numpy(float)
    y = d[outcome].to_numpy(float)
    a1 = np.linalg.lstsq(_design(p), m1, rcond=None)[0][1]
    a2 = np.linalg.lstsq(_design(p), m2, rcond=None)[0][1]
    full = np.linalg.lstsq(_design(p, m1, m2), y, rcond=None)[0]
    comp_a, comp_b = float(a1 * full[2]), float(a2 * full[3])
    return float(full[1]), comp_a, comp_b, comp_a + comp_b, float(full[1] + comp_a + comp_b)


def _bootstrap_effects(
    data: pd.DataFrame,
    outcome: str,
    n_boot: int,
    cluster_column: str | None,
    seed: int,
) -> np.ndarray:
    """Patient (cluster) bootstrap of ``_effects``; ordinary bootstrap without clusters."""
    rng = np.random.default_rng(seed)
    values = np.empty((n_boot, 5), dtype=float)
    if cluster_column and cluster_column in data:
        groups = list(pd.unique(data[cluster_column]))
        blocks = {g: data.loc[data[cluster_column] == g] for g in groups}
        for i in range(n_boot):
            draw = rng.choice(groups, len(groups), replace=True)
            sample = pd.concat([blocks[g] for g in draw], ignore_index=True)
            values[i] = _effects(sample, outcome)
    else:
        n = len(data)
        for i in range(n_boot):
            values[i] = _effects(data.iloc[rng.integers(0, n, n)], outcome)
    return values


def _bootstrap_summary(draws: np.ndarray) -> tuple[float, float, float, float]:
    """Mean, percentile 95% limits and two-sided p (floor 2 / (B + 1))."""
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return np.nan, np.nan, np.nan, np.nan
    lo, hi = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2.0 * min((np.count_nonzero(draws <= 0) + 1) / (len(draws) + 1),
                           (np.count_nonzero(draws >= 0) + 1) / (len(draws) + 1)))
    return float(draws.mean()), float(lo), float(hi), float(p)


def fit_pair_decomposition(
    data: pd.DataFrame,
    outcome: str = "asymmetry_signed",
    n_boot: int = 1000,
    cluster_column: str | None = "patient",
    seed: int = 123,
    reference: str = "t",
    abundance_estimate: str = "plugin",
) -> dict:
    """Decompose the two-group contrast in ``outcome`` for one pair.

    ``reference`` sets the Wald reference for the total c and the
    organization-associated pathway c' (``"t"``: t_{G-1}, the manuscript's
    primary inference; ``"normal"``: the reference used by the 2026-08-11
    tables).  ``abundance_estimate`` chooses whether ``abundance_component``
    is the plug-in product (identity exact) or the bootstrap mean; the other
    is always reported alongside.  Wald t (or normal) intervals are returned
    for c and c', percentile bootstrap intervals for the product term.
    """
    if abundance_estimate not in {"plugin", "bootstrap_mean"}:
        raise ValueError("abundance_estimate must be 'plugin' or 'bootstrap_mean'")
    needed = ["pathology", "log_count_a", "log_count_b", outcome]
    d = data.dropna(subset=needed).copy()
    if d["pathology"].nunique() != 2 or len(d) < 8:
        raise ValueError("A pair needs two groups and at least eight observations")
    p = d["pathology"].to_numpy(float)
    m1 = d["log_count_a"].to_numpy(float)
    m2 = d["log_count_b"].to_numpy(float)
    y = d[outcome].to_numpy(float)
    clusters = d[cluster_column].to_numpy() if cluster_column and cluster_column in d else None
    n_clusters = len(pd.unique(clusters)) if clusters is not None else len(d)
    total, total_se, total_p = _ols_coef_se_p(_design(p), y, clusters=clusters, reference=reference)
    residual, residual_se, residual_p = _ols_coef_se_p(
        _design(p, m1, m2), y, clusters=clusters, reference=reference
    )
    if reference == "t":
        df = max(n_clusters - 1, 1) if clusters is not None else max(len(d) - 4, 1)
        crit = float(student_t.ppf(0.975, df=df))
    else:
        crit = float(norm.ppf(0.975))
    point = _effects(d, outcome)
    draws = _bootstrap_effects(d, outcome, n_boot, cluster_column, seed)
    comp_mean, comp_lo, comp_hi, comp_p = _bootstrap_summary(draws[:, 3])
    resid_boot, resid_lo, resid_hi, _ = _bootstrap_summary(draws[:, 0])
    comp = point[3] if abundance_estimate == "plugin" else comp_mean
    prop = point[3] / total if abs(total) >= 0.1 else np.nan
    degenerate = bool(np.var(y) == 0.0 or residual_se == 0.0)
    return {
        "n_obs": len(d),
        "n_patients": n_clusters,
        "n_group_0": int((p == 0).sum()),
        "n_group_1": int((p == 1).sum()),
        "median_count_a": float(d["count_a"].median()),
        "median_count_b": float(d["count_b"].median()),
        "pct_images_both_ge_10": float(((d["count_a"] >= 10) & (d["count_b"] >= 10)).mean()),
        "total_effect": total, "total_se": total_se, "total_p": total_p,
        "total_ci_low": total - crit * total_se, "total_ci_high": total + crit * total_se,
        "abundance_adjusted_residual": residual,
        "residual_se": residual_se, "residual_p": residual_p,
        "residual_ci_low": residual - crit * residual_se,
        "residual_ci_high": residual + crit * residual_se,
        "residual_boot_mean": resid_boot, "residual_boot_ci_low": resid_lo,
        "residual_boot_ci_high": resid_hi,
        "abundance_component_a": point[1], "abundance_component_b": point[2],
        "abundance_component": comp,
        "abundance_plugin": point[3], "abundance_boot_mean": comp_mean,
        "abundance_ci_low": comp_lo, "abundance_ci_high": comp_hi, "abundance_p": comp_p,
        "reconstruction_error": point[4] - total,
        "proportion_abundance": prop,
        "suppression": bool(np.isfinite(prop) and (prop < 0 or prop > 1)),
        "degenerate": degenerate,
        "reference": reference,
        "n_boot": int(n_boot),
    }


def _adjust_family(pvalues: pd.Series, method: str = "fdr_by") -> np.ndarray:
    p = pvalues.to_numpy(float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if valid.any():
        out[valid] = multipletests(p[valid], method=method)[1]
    return out


def add_by_qvalues(results: pd.DataFrame, fdr_method: str = "fdr_by",
                   exclude_degenerate: bool = True) -> pd.DataFrame:
    """Add q-values by hypothesis family (total, abundance, organization).

    Benjamini--Yekutieli controls the false discovery rate under arbitrary
    dependence, which covers the repeated use of the same cell types across
    pairs and the shared patients.  Pairs whose outcome is identically zero in
    every image (``degenerate``) have zero standard errors and p = 0; they carry
    no evidence and are left out of the families when ``exclude_degenerate``.
    """
    results = results.copy()
    keep = ~results["degenerate"].astype(bool) if exclude_degenerate and "degenerate" in results else pd.Series(True, index=results.index)
    for family in ("total", "abundance", "residual"):
        q = np.full(len(results), np.nan)
        q[keep.to_numpy()] = _adjust_family(results.loc[keep, f"{family}_p"], fdr_method)
        results[f"{family}_q_by"] = q
    a = results["abundance_q_by"] < 0.05
    r = results["residual_q_by"] < 0.05
    results["component_pattern"] = np.select(
        [a & r, a & ~r, ~a & r],
        ["both detectable", "abundance only detectable", "residual only detectable"],
        default="neither detectable",
    )
    return results


def decompose_pair_table(
    pair_table: pd.DataFrame | str | Path,
    outcome: str = "asymmetry_signed",
    n_boot: int = 1000,
    cluster_column: str | None = "patient",
    seed: int = 123,
    min_cells_per_type: int | None = None,
    min_observations_per_group: int = 10,
    fdr_method: str = "fdr_by",
    reference: str = "t",
    abundance_estimate: str = "plugin",
    exclude_degenerate: bool = True,
) -> pd.DataFrame:
    """Decompose every pair with enough images per group; BY q-values by family.

    Pairs are processed in sorted order with seeds drawn from ``seed`` so that
    the result does not depend on which pairs are present.  Degenerate pairs
    (outcome identically zero) are kept in the table with ``degenerate=True``
    and, by default, excluded from the q-value families.
    """
    table = pd.read_csv(pair_table) if isinstance(pair_table, (str, Path)) else pair_table.copy()
    rows = []
    rng = np.random.default_rng(seed)
    for pair, block in table.groupby("cell_pair", sort=True):
        if min_cells_per_type is not None:
            block = block.loc[(block["count_a"] >= min_cells_per_type) &
                              (block["count_b"] >= min_cells_per_type)]
        counts = block["pathology"].value_counts()
        if len(counts) != 2 or counts.min() < min_observations_per_group:
            continue
        try:
            result = fit_pair_decomposition(
                block, outcome=outcome, n_boot=n_boot,
                cluster_column=cluster_column,
                seed=int(rng.integers(1, 2**31 - 1)),
                reference=reference, abundance_estimate=abundance_estimate,
            )
            rows.append({"cell_pair": pair, **result})
        except (ValueError, np.linalg.LinAlgError):
            continue
    results = pd.DataFrame(rows)
    if results.empty:
        return results
    results = add_by_qvalues(results, fdr_method, exclude_degenerate=exclude_degenerate)
    return results.sort_values("total_effect", key=np.abs, ascending=False).reset_index(drop=True)
