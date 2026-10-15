"""Tests for the patient-level inference and the pair-level checks."""

import numpy as np
import pandas as pd
import pytest

from asymmetry_decomp.core import (
    _design,
    _ols_coef_se_p,
    add_by_qvalues,
    decompose_pair_table,
    fit_pair_decomposition,
)
from asymmetry_decomp.inference import (
    abundance_family,
    boot_p,
    cluster_fit,
    clustered_simulation,
    decomposition_plugin,
    directional,
    interaction_effects,
    mediator_paths,
    simulate_clustered,
    specification_sensitivity,
)


def _pair_table(seed: int = 1, n_patients: int = 20, images: int = 2, shift: float = 1.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pt in range(n_patients):
        group = pt % 2
        u = rng.normal(0, 0.5)
        for im in range(images):
            m1 = 4 + 0.4 * group + u + rng.normal(0, 0.3)
            m2 = 4 - 0.8 * group + u + rng.normal(0, 0.3)
            y = shift * group + 12 * m1 - 9 * m2 + 3 * u + rng.normal(0, 2)
            rows.append({"pathology": group, "patient": f"p{pt}", "img": f"p{pt}_i{im}",
                         "count_a": np.expm1(m1), "count_b": np.expm1(m2),
                         "log_count_a": m1, "log_count_b": m2,
                         "asymmetry_signed": y, "coverage_a_by_b": 40 + y / 2,
                         "coverage_b_by_a": 40 - y / 2, "coverage_symmetric": 40.0,
                         "cell_pair": "A × B"})
    return pd.DataFrame(rows)


def test_t_reference_p_is_larger_than_normal_p():
    d = _pair_table()
    x = _design(d.pathology.to_numpy(float), d.log_count_a.to_numpy(float), d.log_count_b.to_numpy(float))
    y = d.asymmetry_signed.to_numpy(float)
    cl = d.patient.to_numpy()
    b_n, se_n, p_n = _ols_coef_se_p(x, y, clusters=cl, reference="normal")
    b_t, se_t, p_t = cluster_fit(x, y, cl, 1)
    assert b_n == b_t and se_n == se_t
    assert p_t > p_n


def test_plugin_identity_is_exact_in_fit_and_in_table():
    d = _pair_table()
    r = fit_pair_decomposition(d, n_boot=49, reference="t", abundance_estimate="plugin")
    assert abs(r["abundance_component"] + r["abundance_adjusted_residual"] - r["total_effect"]) < 1e-9
    assert abs(r["reconstruction_error"]) < 1e-9
    assert r["total_ci_low"] < r["total_effect"] < r["total_ci_high"]
    assert r["residual_ci_low"] < r["abundance_adjusted_residual"] < r["residual_ci_high"]
    res = decompose_pair_table(d, n_boot=49)
    assert len(res) == 1
    assert abs(res.loc[0, "abundance_component"] + res.loc[0, "abundance_adjusted_residual"] - res.loc[0, "total_effect"]) < 1e-9


def test_bootstrap_mean_option_reports_both_estimates():
    d = _pair_table()
    r = fit_pair_decomposition(d, n_boot=49, abundance_estimate="bootstrap_mean")
    assert r["abundance_component"] == r["abundance_boot_mean"]
    assert r["abundance_plugin"] != r["abundance_boot_mean"]


def test_decomposition_plugin_matches_fit():
    d = _pair_table()
    pt = decomposition_plugin(d, "asymmetry_signed")
    r = fit_pair_decomposition(d, n_boot=9)
    assert abs(pt["abundance"] - r["abundance_plugin"]) < 1e-9
    assert abs(pt["c_prime"] - r["abundance_adjusted_residual"]) < 1e-9
    assert abs(pt["c"] - r["total_effect"]) < 1e-9
    assert abs(pt["a1"] * pt["b1"] + pt["a2"] * pt["b2"] - pt["abundance"]) < 1e-12


def test_degenerate_pair_is_flagged_and_left_out_of_q_families():
    live = _pair_table()
    dead = _pair_table(seed=2).assign(asymmetry_signed=0.0, cell_pair="C × D")
    res = decompose_pair_table(pd.concat([live, dead]), n_boot=19)
    flagged = res.set_index("cell_pair")["degenerate"]
    assert bool(flagged["C × D"]) and not bool(flagged["A × B"])
    assert np.isnan(res.set_index("cell_pair").loc["C × D", "residual_q_by"])
    assert np.isfinite(res.set_index("cell_pair").loc["A × B", "residual_q_by"])
    legacy = add_by_qvalues(res.drop(columns=[c for c in res.columns if c.endswith("_q_by") or c == "component_pattern"]), exclude_degenerate=False)
    assert np.isfinite(legacy.set_index("cell_pair").loc["C × D", "residual_q_by"])


def test_bootstrap_p_floor():
    assert boot_p(np.ones(999)) == pytest.approx(2 / 1000)
    assert boot_p(np.ones(9999)) == pytest.approx(2 / 10000)
    assert boot_p(np.array([-1.0, 1.0, -1.0, 1.0])) == 1.0


def test_natural_effects_sum_to_total_under_interaction_model():
    d = _pair_table()
    e = interaction_effects(d, "asymmetry_signed")
    assert abs(e["nde"] + e["nie"] - e["total"]) < 1e-9
    # Without interaction the interaction-model total equals the linear total.
    assert abs(e["total"] - decomposition_plugin(d, "asymmetry_signed")["c"]) < 1.0


def test_specification_sensitivity_rows_and_primary_match():
    d = _pair_table()
    rows = pd.DataFrame(specification_sensitivity(d, "test", seed=5, n_boot=59))
    assert len(rows) == 10
    primary = rows.loc[rows.specification.str.startswith("linear, no interaction"), "c_prime"].iloc[0]
    assert abs(primary - decomposition_plugin(d, "asymmetry_signed")["c_prime"]) < 1e-9
    assert rows.loc[rows.specification.str.contains("natural direct"), "ci_low"].notna().all()


def test_mediator_paths_products_match_plugin():
    d = _pair_table()
    r = mediator_paths(d, n_boot=99, seed=3)
    pt = decomposition_plugin(d, "asymmetry_signed")
    assert abs(r["plugin_abundance"] - pt["abundance"]) < 1e-9
    assert abs(r["alpha_A"] - pt["a1"]) < 1e-9 and abs(r["beta_B"] - pt["b2"]) < 1e-9
    assert r["bootstrap_successes"] <= 99
    assert r["reference"] == "t"


def test_directional_covers_four_outcomes_with_exact_identity():
    d = _pair_table()
    rows = pd.DataFrame(directional(d, "test", seed=7, n_boot=39))
    assert list(rows.outcome) == ["coverage of A by B", "coverage of B by A", "signed asymmetry", "symmetric coverage"]
    assert np.allclose(rows.abundance_plugin + rows.organization, rows.total, atol=1e-9)


def test_abundance_family_skips_small_pairs_and_adds_q():
    big = _pair_table()
    small = _pair_table(seed=4, n_patients=6, images=1).assign(cell_pair="E × F")
    out = abundance_family(pd.concat([big, small]), n_boot=29, seed=11)
    assert list(out.cell_pair) == ["A × B"]
    assert {"total_q", "abundance_q", "organization_q"} <= set(out.columns)


def test_clustered_simulation_runs_small():
    d = simulate_clustered("composition_only", np.random.default_rng(0), n_patients_per_group=4)
    assert len(d) == 16 and d.patient.nunique() == 8
    assert d.loc[d.pathology == 1, "count_a"].mean() > d.loc[d.pathology == 0, "count_a"].mean()
    rep, summ = clustered_simulation(n_replicates=1, n_boot=9, seed=1, verbose=False)
    assert len(rep) == 10 and len(summ) == 10
    assert {"total_detection", "abundance_detection", "organization_detection"} <= set(summ.columns)
