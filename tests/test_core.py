import numpy as np
import pandas as pd

from asymmetry_decomp.core import asymmetry_metrics, fit_pair_decomposition


def test_zero_asymmetry_does_not_imply_no_colocalization():
    a = np.array([[0, 0], [100, 100]], dtype=float)
    b = a.copy()
    result = asymmetry_metrics(a, b, radius=1)
    assert result["asymmetry_signed"] == 0
    assert result["coverage_symmetric"] == 100


def test_linear_decomposition_reconstructs_total():
    rng = np.random.default_rng(1)
    n = 80
    p = np.repeat([0, 1], n // 2)
    m1 = 2 + p + rng.normal(size=n)
    m2 = 2 - 0.5 * p + rng.normal(size=n)
    y = 1.5 * p + 2 * m1 - m2 + rng.normal(scale=0.2, size=n)
    d = pd.DataFrame({
        "pathology": p, "log_count_a": m1, "log_count_b": m2,
        "count_a": np.exp(m1), "count_b": np.exp(m2),
        "asymmetry_signed": y,
    })
    result = fit_pair_decomposition(d, n_boot=49, cluster_column=None)
    assert abs(result["reconstruction_error"]) < 1e-8
