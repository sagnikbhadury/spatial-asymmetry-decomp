"""Patient-level inference for the decomposition, and the checks the manuscript reports.

Everything here works on a pair table (one row per image for one cell-type
pair, columns ``pathology`` (0/1), ``patient``, ``count_a``, ``count_b``,
``log_count_a``, ``log_count_b`` and the outcome columns written by
:func:`asymmetry_decomp.core.build_pair_table`).

* :func:`cluster_fit`: one OLS coefficient with a CR1 patient-clustered
  sandwich standard error and a t_{G-1} reference (G patients).
* :func:`decomposition_plugin`: c, c', the plug-in abundance pathway and the
  four path coefficients.
* :func:`patient_bootstrap`, :func:`boot_p`, :func:`ci`: patient resampling,
  the two-sided bootstrap p-value (floor 2 / (B + 1)) and percentile limits.
* :func:`mediator_paths`: path coefficients alpha_A, alpha_B, beta_A, beta_B
  with their standard errors, the plug-in products, and bootstrap intervals
  for the pathways and the ratio abundance / total.
* :func:`interaction_effects` and :func:`specification_sensitivity`: how the
  organization-associated remainder moves across mediator specifications
  (linear, quadratic log counts, log-count difference, exposure x mediator
  interaction with natural direct and indirect effects, minimum-count subset).
* :func:`abundance_family`: the abundance pathway for every pair with a
  patient bootstrap of B resamples and BY q-values by family.
* :func:`directional`: the decomposition of each directional coverage, the
  signed asymmetry and the symmetric coverage for one pair.
* :func:`simulate_clustered`, :func:`fit_clustered`,
  :func:`clustered_simulation`: the simulation with a patient random effect,
  analysed with the same patient-clustered inference.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .core import _design, _effects, _ols_coef_se_p, asymmetry_metrics

OUTCOMES = (
    ("coverage_a_by_b", "coverage of A by B"),
    ("coverage_b_by_a", "coverage of B by A"),
    ("asymmetry_signed", "signed asymmetry"),
    ("coverage_symmetric", "symmetric coverage"),
)

SCENARIOS = ("null", "composition_only", "directional_architecture",
             "symmetric_colocalization", "mixed")


# ----------------------------------------------------------------------------- helpers
def cluster_fit(x: np.ndarray, y: np.ndarray, clusters: np.ndarray, coef: int) -> tuple[float, float, float]:
    """Coefficient, CR1 cluster-robust SE, two-sided p with a t_{G-1} reference."""
    return _ols_coef_se_p(x, y, coef=coef, clusters=clusters, reference="t")


def decomposition_plugin(d: pd.DataFrame, outcome: str) -> dict:
    """c, c', the plug-in abundance pathway alpha_A beta_A + alpha_B beta_B, and the paths."""
    p = d["pathology"].to_numpy(float); m1 = d["log_count_a"].to_numpy(float); m2 = d["log_count_b"].to_numpy(float)
    y = d[outcome].to_numpy(float)
    a1 = np.linalg.lstsq(_design(p), m1, rcond=None)[0][1]
    a2 = np.linalg.lstsq(_design(p), m2, rcond=None)[0][1]
    full = np.linalg.lstsq(_design(p, m1, m2), y, rcond=None)[0]
    c = np.linalg.lstsq(_design(p), y, rcond=None)[0][1]
    return {"c": c, "c_prime": full[1], "abundance": a1 * full[2] + a2 * full[3], "a1": a1, "a2": a2, "b1": full[2], "b2": full[3]}


def patient_bootstrap(d: pd.DataFrame, fn: Callable[[pd.DataFrame], object], n_boot: int, seed: int,
                      cluster_column: str = "patient") -> list:
    """Resample patients with replacement and apply ``fn`` to each resample.

    Resamples with one group only, or a singular fit, are skipped, so the
    returned list can be shorter than ``n_boot``.
    """
    rng = np.random.default_rng(seed)
    groups = list(pd.unique(d[cluster_column]))
    blocks = {g: d.loc[d[cluster_column] == g] for g in groups}
    out = []
    for _ in range(n_boot):
        draw = rng.choice(groups, len(groups), replace=True)
        s = pd.concat([blocks[g] for g in draw], ignore_index=True)
        if s["pathology"].nunique() < 2:
            continue
        try:
            out.append(fn(s))
        except np.linalg.LinAlgError:
            continue
    return out


def boot_p(values: np.ndarray) -> float:
    """Two-sided bootstrap p-value; cannot fall below 2 / (B + 1)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(min(1.0, 2 * min((np.sum(v <= 0) + 1) / (len(v) + 1), (np.sum(v >= 0) + 1) / (len(v) + 1))))


def ci(values) -> tuple[float, float]:
    """Percentile 2.5% and 97.5% limits."""
    v = np.asarray(values, float)
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


# ----------------------------------------------------------------------------- mediator paths
def mediator_paths(d: pd.DataFrame, outcome: str = "asymmetry_signed", n_boot: int = 999,
                   seed: int = 123, reference: str = "t") -> dict:
    """Path coefficients with cluster-robust SEs, plug-in products and bootstrap intervals.

    Returns alpha_A, alpha_B (group effect on each log count), beta_A, beta_B
    (log count effect on the outcome at fixed group), c' and c with standard
    errors and p-values (``reference`` "t" or "normal"), the plug-in products,
    the bootstrap mean and interval of the abundance pathway, the bootstrap
    interval of c', the ratio abundance / total with its interval, and the
    share of group-explained variance in each mediator.
    """
    d = d.dropna(subset=["pathology", "log_count_a", "log_count_b", outcome]).reset_index(drop=True)
    p = d["pathology"].to_numpy(float)
    m1 = d["log_count_a"].to_numpy(float)
    m2 = d["log_count_b"].to_numpy(float)
    y = d[outcome].to_numpy(float)
    cl = d["patient"].astype(str).to_numpy()
    fit = lambda x, yy, coef=1: _ols_coef_se_p(x, yy, coef=coef, clusters=cl, reference=reference)  # noqa: E731
    a1, a1_se, a1_p = fit(_design(p), m1)
    a2, a2_se, a2_p = fit(_design(p), m2)
    full = _design(p, m1, m2)
    cprime, cprime_se, cprime_p = fit(full, y)
    b1, b1_se, b1_p = fit(full, y, 2)
    b2, b2_se, b2_p = fit(full, y, 3)
    c, c_se, c_p = fit(_design(p), y)
    r2 = {}
    for name, m in (("M_A", m1), ("M_B", m2)):
        beta = np.linalg.lstsq(_design(p), m, rcond=None)[0]
        r2[name] = 1 - np.var(m - _design(p) @ beta) / np.var(m)
    rng = np.random.default_rng(seed)
    groups = list(pd.unique(d["patient"]))
    blocks = {g: d.loc[d["patient"] == g] for g in groups}
    ratio, ab, org = [], [], []
    for _ in range(n_boot):
        draw = rng.choice(groups, len(groups), replace=True)
        s = pd.concat([blocks[g] for g in draw], ignore_index=True)
        if s["pathology"].nunique() < 2:
            continue
        res = _effects(s, outcome)  # (c', comp_a, comp_b, comp, total)
        ab.append(res[3]); org.append(res[0])
        if abs(res[4]) > 0.1:
            ratio.append(res[3] / res[4])
    q = lambda v: tuple(np.quantile(v, [0.025, 0.975]))  # noqa: E731
    out = {
        "n_images": len(d), "n_patients": d["patient"].nunique(),
        "alpha_A": a1, "alpha_A_se": a1_se, "alpha_A_p": a1_p, "alpha_B": a2, "alpha_B_se": a2_se, "alpha_B_p": a2_p,
        "beta_A": b1, "beta_A_se": b1_se, "beta_A_p": b1_p, "beta_B": b2, "beta_B_se": b2_se, "beta_B_p": b2_p,
        "c_prime": cprime, "c_prime_se": cprime_se, "c_prime_p": cprime_p, "c": c, "c_se": c_se, "c_p": c_p,
        "plugin_alphaA_betaA": a1 * b1, "plugin_alphaB_betaB": a2 * b2, "plugin_abundance": a1 * b1 + a2 * b2,
        "boot_abundance_mean": float(np.mean(ab)), "boot_abundance_lo": q(ab)[0], "boot_abundance_hi": q(ab)[1],
        "boot_org_lo": q(org)[0], "boot_org_hi": q(org)[1],
        "ratio_plugin": (a1 * b1 + a2 * b2) / c if abs(c) > 0.1 else np.nan,
        "ratio_boot_lo": q(ratio)[0] if ratio else np.nan, "ratio_boot_hi": q(ratio)[1] if ratio else np.nan,
        "share_boot_ratio_above_1": float(np.mean(np.asarray(ratio) > 1)) if ratio else np.nan,
        "share_boot_abundance_above_0": float(np.mean(np.asarray(ab) > 0)),
        "r2_MA_on_group": r2["M_A"], "r2_MB_on_group": r2["M_B"], "bootstrap_successes": len(ab),
        "reference": reference,
    }
    return out


def mediator_distribution(d: pd.DataFrame, g0: str, g1: str) -> list[dict]:
    """Group-wise summaries of counts, log counts and the four outcomes."""
    rows = []
    for g, name in ((0, g0), (1, g1)):
        s = d[d.pathology == g]
        for col, label in (("count_a", "count of A"), ("count_b", "count of B"), ("log_count_a", "M_A = log(n_A+1)"), ("log_count_b", "M_B = log(n_B+1)"),
                           ("coverage_a_by_b", "C_{A|B}"), ("coverage_b_by_a", "C_{B|A}"), ("asymmetry_signed", "signed asymmetry"), ("coverage_symmetric", "symmetric coverage")):
            v = s[col]
            rows.append({"group": name, "variable": label, "n": len(v), "mean": v.mean(), "sd": v.std(ddof=1),
                         "q25": v.quantile(.25), "median": v.median(), "q75": v.quantile(.75)})
    return rows


# ----------------------------------------------------------------------------- specification sensitivity
def interaction_effects(d: pd.DataFrame, outcome: str) -> dict:
    """Linear model with X x M interactions; natural direct and indirect effects for X: 0 -> 1."""
    p = d["pathology"].to_numpy(float); m1 = d["log_count_a"].to_numpy(float); m2 = d["log_count_b"].to_numpy(float)
    y = d[outcome].to_numpy(float)
    x = np.column_stack([np.ones(len(p)), p, m1, m2, p * m1, p * m2])
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    a1 = np.linalg.lstsq(_design(p), m1, rcond=None)[0]; a2 = np.linalg.lstsq(_design(p), m2, rcond=None)[0]
    m1_0, m2_0 = a1[0], a2[0]                      # E[M | X = 0]
    al1, al2 = a1[1], a2[1]
    nde = b[1] + b[4] * m1_0 + b[5] * m2_0          # direct effect holding mediators at their X = 0 means
    nie = al1 * (b[2] + b[4]) + al2 * (b[3] + b[5])  # indirect effect evaluated at X = 1
    total = nde + nie
    return {"nde": nde, "nie": nie, "total": total, "theta1": b[4], "theta2": b[5]}


def specification_sensitivity(d: pd.DataFrame, label: str, seed: int, outcome: str = "asymmetry_signed",
                              n_boot: int = 1999, min_cells: int = 10) -> list[dict]:
    """The organization-associated remainder under five mediator specifications.

    Rows: linear no-interaction (primary); quadratic log counts; log-count
    difference only; interaction model (group coefficient at the mean
    mediators, the two interaction coefficients, and natural direct, indirect
    and total effects with a patient bootstrap); the linear model on images
    with at least ``min_cells`` cells of each type.
    """
    rows = []
    cl = d["patient"].astype(str).to_numpy()
    p = d["pathology"].to_numpy(float); m1 = d["log_count_a"].to_numpy(float); m2 = d["log_count_b"].to_numpy(float)
    y = d[outcome].to_numpy(float)
    G = len(pd.unique(cl))
    # 1. primary linear no-interaction
    b, se, pv = cluster_fit(_design(p, m1, m2), y, cl, 1)
    rows.append({"pair": label, "specification": "linear, no interaction (primary)", "c_prime": b, "se": se, "p_t": pv, "n_images": len(d), "n_patients": G})
    # 2. quadratic log counts
    x = np.column_stack([np.ones(len(p)), p, m1, m2, m1 ** 2, m2 ** 2])
    b, se, pv = cluster_fit(x, y, cl, 1)
    rows.append({"pair": label, "specification": "quadratic log counts", "c_prime": b, "se": se, "p_t": pv, "n_images": len(d), "n_patients": G})
    # 3. log-count difference only
    x = np.column_stack([np.ones(len(p)), p, m1 - m2])
    b, se, pv = cluster_fit(x, y, cl, 1)
    rows.append({"pair": label, "specification": "log-count difference only", "c_prime": b, "se": se, "p_t": pv, "n_images": len(d), "n_patients": G})
    # 4. exposure x mediator interaction: coefficient tests and NDE/NIE with bootstrap
    m1c, m2c = m1 - m1.mean(), m2 - m2.mean()
    x = np.column_stack([np.ones(len(p)), p, m1c, m2c, p * m1c, p * m2c])
    b_mean, se_mean, p_mean = cluster_fit(x, y, cl, 1)
    th1, se1, p1 = cluster_fit(x, y, cl, 4); th2, se2, p2 = cluster_fit(x, y, cl, 5)
    rows.append({"pair": label, "specification": "interaction model: X coefficient at mean mediators", "c_prime": b_mean, "se": se_mean, "p_t": p_mean, "n_images": len(d), "n_patients": G})
    rows.append({"pair": label, "specification": "interaction model: X x log count A", "c_prime": th1, "se": se1, "p_t": p1, "n_images": len(d), "n_patients": G})
    rows.append({"pair": label, "specification": "interaction model: X x log count B", "c_prime": th2, "se": se2, "p_t": p2, "n_images": len(d), "n_patients": G})
    point = interaction_effects(d, outcome)
    draws = patient_bootstrap(d, lambda s: interaction_effects(s, outcome), n_boot, seed)
    for key, name in (("nde", "interaction model: natural direct effect"), ("nie", "interaction model: natural indirect effect"), ("total", "interaction model: total (NDE + NIE)")):
        v = np.array([r[key] for r in draws]); lo, hi = ci(v)
        rows.append({"pair": label, "specification": name, "c_prime": point[key], "se": float(v.std(ddof=1)), "p_t": boot_p(v), "ci_low": lo, "ci_high": hi, "n_images": len(d), "n_patients": G})
    # 5. minimum-count subset
    s = d[(d.count_a >= min_cells) & (d.count_b >= min_cells)]
    cls = s["patient"].astype(str).to_numpy()
    b, se, pv = cluster_fit(_design(s["pathology"].to_numpy(float), s["log_count_a"].to_numpy(float), s["log_count_b"].to_numpy(float)), s[outcome].to_numpy(float), cls, 1)
    rows.append({"pair": label, "specification": f"linear, images with >= {min_cells} cells of each type", "c_prime": b, "se": se, "p_t": pv, "n_images": len(s), "n_patients": len(pd.unique(cls))})
    return rows


# ----------------------------------------------------------------------------- abundance family
def abundance_family(pairs: pd.DataFrame, n_boot: int, seed: int, min_images: int = 10,
                     outcome: str = "asymmetry_signed") -> pd.DataFrame:
    """Total, plug-in abundance pathway (B-resample bootstrap) and remainder for every pair.

    Pairs with fewer than ``min_images`` images in either group are skipped.
    q-values are Benjamini--Yekutieli within each of the three families.
    """
    rows = []
    rng = np.random.default_rng(seed)
    for pair, d in pairs.groupby("cell_pair", sort=True):
        d = d.dropna(subset=[outcome, "log_count_a", "log_count_b"])
        if (d.pathology == 0).sum() < min_images or (d.pathology == 1).sum() < min_images:
            continue
        cl = d["patient"].astype(str).to_numpy()
        pt = decomposition_plugin(d, outcome)
        c, c_se, c_p = cluster_fit(_design(d.pathology.to_numpy(float)), d[outcome].to_numpy(float), cl, 1)
        cp, cp_se, cp_p = cluster_fit(_design(d.pathology.to_numpy(float), d.log_count_a.to_numpy(float), d.log_count_b.to_numpy(float)), d[outcome].to_numpy(float), cl, 1)
        draws = np.array(patient_bootstrap(d, lambda s: decomposition_plugin(s, outcome)["abundance"], n_boot, int(rng.integers(1, 2**31 - 1))))
        lo, hi = ci(draws)
        rows.append({"cell_pair": pair, "n_images": len(d), "n_patients": len(pd.unique(cl)), "total": c, "total_se": c_se, "total_p_t": c_p,
                     "abundance_plugin": pt["abundance"], "abundance_boot_mean": float(draws.mean()), "abundance_ci_low": lo, "abundance_ci_high": hi,
                     "abundance_p_boot": boot_p(draws), "organization": cp, "organization_se": cp_se, "organization_p_t": cp_p, "n_boot": len(draws)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col in ("total_p_t", "abundance_p_boot", "organization_p_t"):
        out[col.replace("_p_t", "_q").replace("_p_boot", "_q")] = multipletests(out[col], method="fdr_by")[1]
    return out


# ----------------------------------------------------------------------------- directional decompositions
def directional(d: pd.DataFrame, label: str, seed: int, n_boot: int = 1999) -> list[dict]:
    """Decompose each directional coverage, the signed asymmetry and the symmetric coverage."""
    rows = []
    cl = d["patient"].astype(str).to_numpy()
    for outcome, name in OUTCOMES:
        pt = decomposition_plugin(d, outcome)
        c, c_se, c_p = cluster_fit(_design(d.pathology.to_numpy(float)), d[outcome].to_numpy(float), cl, 1)
        cp, cp_se, cp_p = cluster_fit(_design(d.pathology.to_numpy(float), d.log_count_a.to_numpy(float), d.log_count_b.to_numpy(float)), d[outcome].to_numpy(float), cl, 1)
        draws = np.array(patient_bootstrap(d, lambda s, o=outcome: decomposition_plugin(s, o)["abundance"], n_boot, seed))
        lo, hi = ci(draws)
        rows.append({"pair": label, "outcome": name, "total": c, "total_se": c_se, "total_p_t": c_p, "abundance_plugin": pt["abundance"], "abundance_ci_low": lo, "abundance_ci_high": hi,
                     "abundance_p_boot": boot_p(draws), "organization": cp, "organization_se": cp_se, "organization_p_t": cp_p})
    return rows


# ----------------------------------------------------------------------------- clustered simulation
def simulate_clustered(scenario: str, rng: np.random.Generator, n_patients_per_group: int = 10, images_per_patient: int = 2,
                       side: float = 500.0, radius: float = 30.0, sd_patient: float = 0.3) -> pd.DataFrame:
    """Two-type point patterns with a patient random effect.

    Images of one simulated patient share a log-normal multiplier on both
    counts (SD ``sd_patient`` on the log scale) and a shared jitter scale, so
    images within a patient are positively correlated.  Scenarios: ``null``;
    ``composition_only`` (Poisson means 190/70 instead of 120/120 in group 1);
    ``directional_architecture`` (B cells placed around a random tenth of the
    A cells); ``symmetric_colocalization`` (equal counts, B placed around A);
    ``mixed`` (counts and directional placement both change).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    rows = []
    for group in (0, 1):
        composition = scenario in {"composition_only", "mixed"} and group == 1
        directional_ = scenario in {"directional_architecture", "mixed"} and group == 1
        symmetric = scenario == "symmetric_colocalization" and group == 1
        mean_a, mean_b = ((190, 70) if composition else (120, 120))
        for pt in range(n_patients_per_group):
            mult = float(np.exp(rng.normal(0, sd_patient)))
            jitter = radius / 5 * float(np.exp(rng.normal(0, 0.2)))
            for im in range(images_per_patient):
                na = max(20, int(rng.poisson(mean_a * mult)))
                nb = na if scenario == "symmetric_colocalization" else max(20, int(rng.poisson(mean_b * mult)))
                a = rng.uniform(0, side, size=(na, 2))
                if directional_:
                    anchors = rng.choice(na, size=max(3, na // 10), replace=False)
                    b = np.clip(a[rng.choice(anchors, size=nb, replace=True)] + rng.normal(0, jitter, size=(nb, 2)), 0, side)
                elif symmetric:
                    b = np.clip(a[rng.choice(na, size=nb, replace=(nb > na))] + rng.normal(0, jitter, size=(nb, 2)), 0, side)
                else:
                    b = rng.uniform(0, side, size=(nb, 2))
                met = asymmetry_metrics(a, b, radius)
                rows.append({"pathology": group, "patient": f"g{group}_p{pt}", "img": f"g{group}_p{pt}_i{im}", "count_a": na, "count_b": nb,
                             "log_count_a": np.log1p(na), "log_count_b": np.log1p(nb), **met})
    return pd.DataFrame(rows)


def fit_clustered(d: pd.DataFrame, outcome: str, n_boot: int, seed: int) -> dict:
    """Total, plug-in abundance pathway (patient bootstrap p) and remainder with t_{G-1} p-values."""
    cl = d["patient"].astype(str).to_numpy()
    pt = decomposition_plugin(d, outcome)
    c, c_se, c_p = cluster_fit(_design(d.pathology.to_numpy(float)), d[outcome].to_numpy(float), cl, 1)
    cp, cp_se, cp_p = cluster_fit(_design(d.pathology.to_numpy(float), d.log_count_a.to_numpy(float), d.log_count_b.to_numpy(float)), d[outcome].to_numpy(float), cl, 1)
    draws = np.array(patient_bootstrap(d, lambda s, o=outcome: decomposition_plugin(s, o)["abundance"], n_boot, seed))
    return {"total": c, "total_p": c_p, "abundance": pt["abundance"], "abundance_p": boot_p(draws), "organization": cp, "organization_p": cp_p}


def clustered_simulation(n_replicates: int = 100, n_boot: int = 199, seed: int = 20261014,
                         verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detection rates (p < 0.05) and median estimates by scenario and outcome."""
    rng = np.random.default_rng(seed)
    rows = []
    for sc in SCENARIOS:
        for rep in range(n_replicates):
            d = simulate_clustered(sc, np.random.default_rng(int(rng.integers(1, 2**31 - 1))))
            for outcome in ("asymmetry_signed", "coverage_symmetric"):
                res = fit_clustered(d, outcome, n_boot, int(rng.integers(1, 2**31 - 1)))
                rows.append({"scenario": sc, "replicate": rep, "outcome": outcome, **res})
        if verbose:
            print(f"clustered simulation: {sc} done", flush=True)
    rep = pd.DataFrame(rows)
    summ = rep.groupby(["scenario", "outcome"]).agg(total_detection=("total_p", lambda x: (x < .05).mean()), abundance_detection=("abundance_p", lambda x: (x < .05).mean()),
                                                     organization_detection=("organization_p", lambda x: (x < .05).mean()), median_total=("total", "median"),
                                                     median_abundance=("abundance", "median"), median_organization=("organization", "median")).reset_index()
    return rep, summ
