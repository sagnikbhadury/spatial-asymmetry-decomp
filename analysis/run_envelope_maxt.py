"""Global envelope over radius combined with bootstrap max-T over pairs.

The radius scan in ``run_interaction_joint_test.py`` applies Benjamini
corrections separately at each radius and therefore has no error control
across scale: a pair examined at seven radii gets seven chances.  Benjamini
--Yekutieli, applied per radius, then over-corrects in the other direction
by bounding worst-case dependence among tests that share cell types and are
computed on nested neighbourhoods of the same images.

This script replaces both with a single resampling procedure.

Radius dimension
    For each pair the two-degree-of-freedom Wald statistic is a function of
    radius, W_j(r).  A studentized maximum over r is the global-envelope
    test statistic (Myllymaki et al., JRSS-B 79:381-404, 2017): the observed
    curve is compared with bootstrap curves over the whole interval at once
    rather than at a chosen scale.

Pair dimension
    The null distribution of the maximum of that statistic across pairs
    gives Westfall--Young style single-step control of the family-wise error
    rate (Westfall & Young, 1993).  Because dependence is estimated from the
    resamples rather than bounded, this is materially less conservative than
    Benjamini--Yekutieli while remaining valid under arbitrary dependence.

Every pair and radius shares the *same* patient resample within a replicate,
which is what makes the cross-pair and cross-radius dependence show up in
the null distribution.  Patients are resampled whole, so each replicate
preserves the association between pathology, cell abundance, and spatial
organization that a label permutation would destroy.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from asymmetry_decomp.interaction import build_interaction_table

OUT = PROJECT / "revision_outputs"
DATA = PROJECT / "data"

RADII = [20.0, 30.0, 40.0, 55.0, 70.0, 85.0, 110.0]
UNIT_UM = 0.377
N_BOOT = 999
MIN_IMAGES_PER_GROUP = 10
MIN_PATIENTS_PER_GROUP = 5
SEED = 20260811


def load_cells(filename: str) -> pd.DataFrame:
    cells = pd.read_csv(DATA / filename).dropna(subset=["type", "X", "Y"]).copy()
    cells["type"] = cells["type"].astype(str)
    levels = sorted(cells["pathology"].dropna().unique())
    cells["pathology"] = cells["pathology"].map({v: i for i, v in enumerate(levels)})
    return cells


def _stacked_wald(p, m1, m2, y_ab, y_ba, block_ends, n_clusters):
    """Two-direction SUR fit with a patient-clustered 2 df Wald statistic.

    Rows must already be grouped by cluster; ``block_ends`` gives the
    exclusive end index of each cluster block in the *image* ordering.
    """
    n = len(p)
    one, zero = np.ones(n), np.zeros(n)
    top = np.column_stack([one, zero, p, zero, m1, m2, zero, zero])
    bot = np.column_stack([zero, one, zero, p, zero, zero, m1, m2])
    x = np.vstack([top, bot])
    y = np.concatenate([y_ab, y_ba])

    xtx = x.T @ x
    try:
        beta = np.linalg.solve(xtx, x.T @ y)
    except np.linalg.LinAlgError:
        return None, None, None
    resid = y - x @ beta

    # Each cluster contributes its rows from both stacked halves.
    starts = np.concatenate([[0], block_ends[:-1]])
    xe = x * resid[:, None]
    score = np.add.reduceat(xe[:n], starts, axis=0) + \
        np.add.reduceat(xe[n:], starts, axis=0)

    k = x.shape[1]
    g = n_clusters
    correction = (g / max(g - 1, 1)) * ((2 * n - 1) / max(2 * n - k, 1))
    try:
        bread = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return None, None, None
    cov = correction * bread @ score.T @ score @ bread

    idx = [2, 3]
    b = beta[idx]
    v = cov[np.ix_(idx, idx)]
    try:
        wald = float(b @ np.linalg.solve(v, b))
    except np.linalg.LinAlgError:
        return None, None, None
    if not np.isfinite(wald) or wald < 0:
        return None, None, None
    return wald, b, v


class PairData:
    """Image-level arrays for one pair at one radius, grouped by patient."""

    __slots__ = ("rows_by_patient", "p", "m1", "m2", "y_ab", "y_ba")

    def __init__(self, block: pd.DataFrame, patient_codes: dict):
        codes = block["patient"].map(patient_codes).to_numpy()
        order = np.argsort(codes, kind="stable")
        block = block.iloc[order]
        codes = codes[order]
        self.p = block["pathology"].to_numpy(float)
        self.m1 = block["log_count_a"].to_numpy(float)
        self.m2 = block["log_count_b"].to_numpy(float)
        self.y_ab = block["log_j_emp_ab"].to_numpy(float)
        self.y_ba = block["log_j_emp_ba"].to_numpy(float)
        self.rows_by_patient = {
            c: np.flatnonzero(codes == c) for c in np.unique(codes)
        }

    def observed(self):
        ends = np.cumsum([len(v) for v in self.rows_by_patient.values()])
        return _stacked_wald(self.p, self.m1, self.m2, self.y_ab, self.y_ba,
                             ends, len(self.rows_by_patient))

    def resampled(self, draw):
        parts = [self.rows_by_patient[d] for d in draw if d in self.rows_by_patient]
        if len(parts) < 4:
            return None
        lens = [len(q) for q in parts]
        idx = np.concatenate(parts)
        ends = np.cumsum(lens)
        p = self.p[idx]
        if len(np.unique(p)) != 2:
            return None
        return _stacked_wald(p, self.m1[idx], self.m2[idx],
                             self.y_ab[idx], self.y_ba[idx], ends, len(parts))


def collect(cells: pd.DataFrame) -> tuple[dict, list, dict]:
    """Build pair data for every radius; keep pairs supported at all radii."""
    patients = sorted(cells["patient"].unique())
    patient_codes = {q: i for i, q in enumerate(patients)}
    per_radius: dict[float, dict[str, PairData]] = {}
    for radius in RADII:
        t0 = time.time()
        table = build_interaction_table(cells, radius=radius)
        table = table.dropna(subset=["log_j_emp_ab", "log_j_emp_ba",
                                     "log_count_a", "log_count_b", "pathology"])
        store = {}
        for pair, block in table.groupby("cell_pair"):
            counts = block["pathology"].value_counts()
            if len(counts) != 2 or counts.min() < MIN_IMAGES_PER_GROUP:
                continue
            store[pair] = PairData(block, patient_codes)
        per_radius[radius] = store
        print(f"    r={radius:5.0f} (~{radius * UNIT_UM:4.1f} um): "
              f"{len(store):3d} supported pairs  [{time.time() - t0:.0f}s]",
              flush=True)

    common = sorted(set.intersection(*(set(s) for s in per_radius.values())))
    print(f"    pairs supported at all {len(RADII)} radii: {len(common)}")
    return per_radius, common, patient_codes


def run_cohort(name: str, cells: pd.DataFrame) -> pd.DataFrame:
    print(f"\n=== {name} ===", flush=True)
    per_radius, pairs, patient_codes = collect(cells)
    if not pairs:
        print("    no pairs supported at every radius")
        return pd.DataFrame()

    n_pairs, n_rad = len(pairs), len(RADII)
    obs = np.full((n_pairs, n_rad), np.nan)
    obs_beta = np.full((n_pairs, n_rad, 2), np.nan)
    for j, pair in enumerate(pairs):
        for k, radius in enumerate(RADII):
            w, b, _ = per_radius[radius][pair].observed()
            if w is not None:
                obs[j, k] = w
                obs_beta[j, k] = b

    # Patient-level pathology, used to keep resamples non-degenerate.
    pat_path = (cells.groupby("patient")["pathology"].first()
                .reindex(sorted(patient_codes)).to_numpy())
    n_patients = len(pat_path)

    print(f"    bootstrapping {N_BOOT} replicates over "
          f"{n_pairs} pairs x {n_rad} radii ...", flush=True)
    rng = np.random.default_rng(SEED)
    null = np.full((N_BOOT, n_pairs, n_rad), np.nan)
    t0 = time.time()
    for b in range(N_BOOT):
        for _ in range(50):
            draw = rng.integers(0, n_patients, n_patients)
            groups = pat_path[draw]
            if min((groups == 0).sum(), (groups == 1).sum()) >= MIN_PATIENTS_PER_GROUP:
                break
        for j, pair in enumerate(pairs):
            for k, radius in enumerate(RADII):
                res = per_radius[radius][pair].resampled(draw)
                if res is None:
                    continue
                _, bstar, vstar = res
                if bstar is None:
                    continue
                # Centre on the observed estimate: this converts the
                # bootstrap sampling distribution into a null reference.
                bobs = obs_beta[j, k]
                if not np.isfinite(bobs).all():
                    continue
                d = bstar - bobs
                try:
                    null[b, j, k] = float(d @ np.linalg.solve(vstar, d))
                except np.linalg.LinAlgError:
                    continue
        if (b + 1) % 100 == 0:
            rate = (b + 1) / (time.time() - t0)
            print(f"      {b + 1}/{N_BOOT}  ({rate:.1f}/s)", flush=True)

    # Studentize each radius by its own bootstrap null, then take the
    # maximum over radius: the global-envelope statistic for the pair.
    mu = np.nanmean(null, axis=0)
    sd = np.nanstd(null, axis=0, ddof=1)
    sd = np.where((sd > 0) & np.isfinite(sd), sd, np.nan)

    z_obs = (obs - mu) / sd
    z_null = (null - mu[None]) / sd[None]
    s_obs = np.nanmax(z_obs, axis=1)                    # per pair
    s_null = np.nanmax(z_null, axis=2)                  # replicate x pair

    # Per-pair global envelope p-value (radius controlled, pairs not).
    global_p = (1.0 + np.nansum(s_null >= s_obs[None], axis=0)) / (N_BOOT + 1.0)

    # Westfall--Young single-step max-T across pairs (both controlled).
    m_null = np.nanmax(s_null, axis=1)                  # replicate
    maxt_p = np.array([(1.0 + np.sum(m_null >= s)) / (N_BOOT + 1.0) for s in s_obs])

    rows = []
    for j, pair in enumerate(pairs):
        best = int(np.nanargmax(z_obs[j])) if np.isfinite(z_obs[j]).any() else 0
        bobs = obs_beta[j, best]
        rows.append({
            "cohort": name, "cell_pair": pair,
            "peak_radius_units": RADII[best],
            "peak_radius_um": round(RADII[best] * UNIT_UM, 1),
            "wald_at_peak": obs[j, best],
            "pointwise_p_at_peak": float(chi2.sf(obs[j, best], 2)),
            "shift_ab_at_peak": float(bobs[0]),
            "shift_ba_at_peak": float(bobs[1]),
            "envelope_stat": s_obs[j],
            "global_envelope_p": global_p[j],
            "maxt_fwer_p": maxt_p[j],
        })
    res = pd.DataFrame(rows).sort_values("maxt_fwer_p").reset_index(drop=True)
    return res


def main() -> None:
    pd.set_option("display.width", 250)
    frames = []
    for name, filename in (("crc", "CRC_data_cleaned_corrected.csv"),
                           ("pancreatic", "IPMN1_PDAC2_data_cleaned.csv")):
        res = run_cohort(name, load_cells(filename))
        if not res.empty:
            frames.append(res)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(OUT / "envelope_maxt_results.csv", index=False)

    for name, blk in combined.groupby("cohort"):
        print(f"\n=== {name}: top pairs by max-T FWER p ===")
        cols = ["cell_pair", "peak_radius_um", "wald_at_peak",
                "pointwise_p_at_peak", "shift_ab_at_peak", "shift_ba_at_peak",
                "global_envelope_p", "maxt_fwer_p"]
        print(blk[cols].head(10).round(4).to_string(index=False))
        print(f"  global envelope p<0.05 (radius controlled): "
              f"{int((blk.global_envelope_p < 0.05).sum())}/{len(blk)}")
        print(f"  max-T FWER p<0.05 (radius AND pairs controlled): "
              f"{int((blk.maxt_fwer_p < 0.05).sum())}/{len(blk)}")


if __name__ == "__main__":
    main()
