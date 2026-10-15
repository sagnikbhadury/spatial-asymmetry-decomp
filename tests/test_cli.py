"""End-to-end test of the command line on a small simulated cell table."""

import json

import numpy as np
import pandas as pd

from asymmetry_decomp.cli import main


def _cells(seed: int = 0, n_patients: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pt in range(n_patients):
        group = "IPMN" if pt % 2 == 0 else "PDAC"
        for im in range(2):
            na = rng.poisson(120)
            nb = rng.poisson(70 if group == "PDAC" else 120)
            a = rng.uniform(0, 500, size=(na, 2))
            b = rng.uniform(0, 500, size=(nb, 2))
            c = rng.uniform(0, 500, size=(rng.poisson(40), 2))
            for kind, xy in (("A", a), ("B", b), ("C", c)):
                for x, y in xy:
                    rows.append({"pathology": group, "patient": f"p{pt}", "img": f"p{pt}_i{im}", "X": x, "Y": y, "type": kind})
    return pd.DataFrame(rows)


def test_analyze_and_inspect(tmp_path):
    cells = tmp_path / "cells.csv"
    _cells().to_csv(cells, index=False)
    out = tmp_path / "res"
    main(["analyze", "--cells", str(cells), "--out", str(out), "--bootstraps", "29", "--radius", "30"])
    table = pd.read_csv(out / "pair_tables.csv")
    assert set(table.cell_pair) == {"A × B", "A × C", "B × C"}
    assert set(table.pathology) == {0, 1}
    res = pd.read_csv(out / "decomposition_signed_asymmetry.csv")
    assert len(res) == 3
    assert np.allclose(res.abundance_component + res.abundance_adjusted_residual, res.total_effect, atol=1e-9)
    assert (out / "decomposition_symmetric_coverage.csv").exists()
    settings = json.loads((out / "settings.json").read_text())
    assert settings["groups"] == {"0": "IPMN", "1": "PDAC"}
    assert settings["bootstrap_p_floor"] == 2 / 30

    main(["inspect", "--pair-table", str(out / "pair_tables.csv"), "--pair", "A × B", "--out", str(out / "ab"), "--bootstraps", "19"])
    for name in ("mediator_paths", "mediator_distribution", "specification_sensitivity", "directional_decomposition"):
        assert (out / "ab" / f"{name}.csv").exists()
    spec = pd.read_csv(out / "ab" / "specification_sensitivity.csv")
    assert len(spec) == 10


def test_pairs_restriction(tmp_path):
    cells = tmp_path / "cells.csv"
    _cells(seed=1).to_csv(cells, index=False)
    out = tmp_path / "res"
    main(["analyze", "--cells", str(cells), "--out", str(out), "--bootstraps", "9", "--pairs", "B,A"])
    table = pd.read_csv(out / "pair_tables.csv")
    assert set(table.cell_pair) == {"A × B"}
