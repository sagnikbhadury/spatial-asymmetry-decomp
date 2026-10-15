"""Joint two-degree-of-freedom test of abundance-free spatial organization.

Reporting whichever of ``colocalization`` or ``imbalance`` happens to be
significant would be selection on the outcome.  The object of interest is
the *pair* of directional indices (log J_AB, log J_BA), so the correct
question is whether pathology shifts that pair at all.

Each image contributes two rows to a seemingly-unrelated regression with
direction-specific intercepts, pathology coefficients, and abundance
coefficients.  Both rows of an image sit in the same patient cluster, so a
patient-clustered sandwich gives the joint covariance of the two pathology
coefficients, and a Wald statistic on both of them is chi-square with 2 df.

This subsumes the two one-dimensional summaries: co-localization is the
sum of the two directional shifts, imbalance is their difference, and the
joint test detects either without having to choose in advance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from asymmetry_decomp.interaction import build_interaction_table

OUT = PROJECT / "revision_outputs"
DATA = PROJECT / "data"

RADII = [30.0, 50.0, 80.0, 110.0]
UNIT_UM = 0.377


def load_cells(filename: str) -> pd.DataFrame:
    cells = pd.read_csv(DATA / filename).dropna(subset=["type", "X", "Y"]).copy()
    cells["type"] = cells["type"].astype(str)
    levels = sorted(cells["pathology"].dropna().unique())
    cells["pathology"] = cells["pathology"].map({v: i for i, v in enumerate(levels)})
    return cells


def _cluster_cov(x: np.ndarray, y: np.ndarray,
                 clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    bread = np.linalg.pinv(x.T @ x)
    n, k = x.shape
    unique = pd.unique(clusters)
    score = np.zeros((len(unique), k))
    for i, group in enumerate(unique):
        use = clusters == group
        score[i] = x[use].T @ resid[use]
    g = len(unique)
    correction = (g / max(g - 1, 1)) * ((n - 1) / max(n - k, 1))
    return beta, correction * bread @ score.T @ score @ bread


def joint_pair_test(block: pd.DataFrame) -> dict | None:
    """Stacked two-direction regression with a 2 df Wald test on pathology."""
    d = block.dropna(subset=["log_j_emp_ab", "log_j_emp_ba",
                             "log_count_a", "log_count_b", "pathology"])
    counts = d["pathology"].value_counts()
    if len(counts) != 2 or counts.min() < 10:
        return None

    p = d["pathology"].to_numpy(float)
    m1 = d["log_count_a"].to_numpy(float)
    m2 = d["log_count_b"].to_numpy(float)
    n = len(d)
    one, zero = np.ones(n), np.zeros(n)

    # Row block for the A-to-B direction, then for B-to-A.
    top = np.column_stack([one, zero, p, zero, m1, m2, zero, zero])
    bot = np.column_stack([zero, one, zero, p, zero, zero, m1, m2])
    x = np.vstack([top, bot])
    y = np.concatenate([d["log_j_emp_ab"].to_numpy(float),
                        d["log_j_emp_ba"].to_numpy(float)])
    clusters = np.concatenate([d["patient"].to_numpy(), d["patient"].to_numpy()])

    beta, cov = _cluster_cov(x, y, clusters)
    idx = [2, 3]                       # the two pathology coefficients
    b = beta[idx]
    v = cov[np.ix_(idx, idx)]
    try:
        wald = float(b @ np.linalg.solve(v, b))
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(wald) or wald < 0:
        return None

    return {
        "n_images": n,
        "n_patients": d["patient"].nunique(),
        "shift_ab": float(b[0]), "shift_ba": float(b[1]),
        # Co-localization rises when both directional log J fall.
        "colocalization_shift": float(-(b[0] + b[1]) / 2.0),
        "imbalance_shift": float(b[0] - b[1]),
        "wald_chi2": wald,
        "joint_p": float(chi2.sf(wald, 2)),
    }


def mechanism(row: pd.Series) -> str:
    if row["shift_ab"] < 0 and row["shift_ba"] < 0:
        return "co-localization increases (both directions)"
    if row["shift_ab"] > 0 and row["shift_ba"] > 0:
        return "exclusion increases (both directions)"
    return "directional: one direction closer, one further"


def main() -> None:
    pd.set_option("display.width", 250)
    frames = []
    for name, filename in (("crc", "CRC_data_cleaned_corrected.csv"),
                           ("pancreatic", "IPMN1_PDAC2_data_cleaned.csv")):
        cells = load_cells(filename)
        for radius in RADII:
            table = build_interaction_table(cells, radius=radius)
            rows = []
            for pair, block in table.groupby("cell_pair"):
                res = joint_pair_test(block)
                if res is not None:
                    rows.append({"cell_pair": pair, **res})
            if not rows:
                print(f"{name} r={radius:.0f}: no estimable pairs")
                continue
            res = pd.DataFrame(rows)
            res["q_bh"] = multipletests(res["joint_p"], method="fdr_bh")[1]
            res["q_by"] = multipletests(res["joint_p"], method="fdr_by")[1]
            res.insert(0, "radius_um_approx", round(radius * UNIT_UM, 1))
            res.insert(0, "radius_units", radius)
            res.insert(0, "cohort", name)
            frames.append(res)
            print(f"{name:>10} r={radius:5.0f} (~{radius * UNIT_UM:4.1f} um) | "
                  f"pairs {len(res):3d} | joint BH q<0.05: "
                  f"{int((res.q_bh < 0.05).sum()):3d} | BY q<0.05: "
                  f"{int((res.q_by < 0.05).sum()):3d} | min p "
                  f"{res.joint_p.min():.3g}", flush=True)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(OUT / "interaction_joint_test.csv", index=False)

    print("\n=== Joint-test hits at BH q<0.05 ===")
    hits = combined[combined.q_bh < 0.05].copy()
    if hits.empty:
        print("none at any radius in either cohort")
    else:
        hits["mechanism"] = hits.apply(mechanism, axis=1)
        print(hits[["cohort", "radius_um_approx", "cell_pair", "n_images",
                    "n_patients", "shift_ab", "shift_ba", "joint_p", "q_bh",
                    "mechanism"]].round(4).to_string(index=False))

    print("\n=== Pancreatic CD4-CD8 across radii (the featured pair) ===")
    panc = combined[combined.cohort == "pancreatic"]
    print(panc[["radius_um_approx", "n_images", "shift_ab", "shift_ba",
                "colocalization_shift", "imbalance_shift", "wald_chi2",
                "joint_p"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
