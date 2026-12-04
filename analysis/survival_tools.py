"""Survival helpers for the clinical-linkage analyses: Cox PH per SD of a feature
(statsmodels PHReg, Efron ties) with a Schoenfeld-residual check, BY q-values,
reverse Kaplan-Meier median follow-up, and a hazard-ratio forest plot.

Expected columns: ``os_months`` (follow-up time), ``died`` (0/1), the feature
columns and the adjustment covariate.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight
from statsmodels.stats.multitest import multipletests


def cox(df: pd.DataFrame, covs: list[str]) -> dict:
    sub = df.dropna(subset=covs + ["os_months", "died"])
    x = sub[covs].to_numpy(float)
    res = PHReg(sub.os_months.to_numpy(float), x, status=sub.died.to_numpy(int), ties="efron").fit()
    out = {"n": len(sub), "events": int(sub.died.sum())}
    ci = res.conf_int()
    for k, c in enumerate(covs):
        out[f"hr_{c}"] = float(np.exp(res.params[k]))
        out[f"lo_{c}"] = float(np.exp(ci[k, 0]))
        out[f"hi_{c}"] = float(np.exp(ci[k, 1]))
        out[f"p_{c}"] = float(res.pvalues[k])
    # Schoenfeld residuals vs rank of event time, first covariate
    sr = res.schoenfeld_residuals
    ev = sub.died.to_numpy(int) == 1
    r = sr[ev, 0]
    t = sub.os_months.to_numpy(float)[ev]
    ok = np.isfinite(r)
    out["ph_rho"], out["ph_p"] = stats.spearmanr(r[ok], t[ok]) if ok.sum() > 3 else (np.nan, np.nan)
    return out


def survival_table(pat: pd.DataFrame, label: str, features: dict,
                   adjust: str = "n1", adjust_name: str = "N") -> pd.DataFrame:
    """Cox per SD of each feature, unadjusted and adjusted for ``adjust``, plus the joint
    pathway model."""
    z = pat.copy()
    for f in features:
        z[f] = (z[f] - z[f].mean()) / z[f].std(ddof=1)
    rows = []
    for f, name in features.items():
        for adj, covs in (("unadjusted", [f]), (f"adjusted for {adjust_name}", [f, adjust])):
            r = cox(z, covs)
            rows.append({"analysis": label, "model": adj, "feature": f, "feature_label": name,
                         "n": r["n"], "events": r["events"], "hr_per_sd": r[f"hr_{f}"],
                         "ci_low": r[f"lo_{f}"], "ci_high": r[f"hi_{f}"], "p": r[f"p_{f}"],
                         "ph_rho": r["ph_rho"], "ph_p": r["ph_p"]})
    t = pd.DataFrame(rows)
    t["q_by"] = np.nan
    for _, idx in t.groupby("model").groups.items():
        t.loc[idx, "q_by"] = multipletests(t.loc[idx, "p"], method="fdr_by")[1]
    # joint model: the two pathway scores together, plus N
    for covs, m in ((["compositional_score", "organization_score"], "joint pathways"),
                    (["compositional_score", "organization_score", adjust], f"joint pathways + {adjust_name}")):
        r = cox(z, covs)
        for f in covs[:2]:
            t.loc[len(t)] = {"analysis": label, "model": m, "feature": f,
                             "feature_label": features[f], "n": r["n"], "events": r["events"],
                             "hr_per_sd": r[f"hr_{f}"], "ci_low": r[f"lo_{f}"],
                             "ci_high": r[f"hi_{f}"], "p": r[f"p_{f}"], "ph_rho": np.nan,
                             "ph_p": np.nan, "q_by": np.nan}
    return t


def reverse_km_median(pat: pd.DataFrame) -> float:
    sf = SurvfuncRight(pat.os_months.to_numpy(float), 1 - pat.died.to_numpy(int))
    return float(sf.quantile(0.5))


def forest(prim: pd.DataFrame, features: dict, path: Path, adjust_label: str) -> None:
    """Unadjusted (open) and adjusted (filled) hazard ratios per SD; no in-figure title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, c1, c2 = "#1f1f1e", "#6b6a64", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "font.family": "DejaVu Sans"})
    adjusted = [m for m in prim.model.unique() if m.startswith("adjusted for")][0]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    lo = min(0.2, 0.9 * prim.ci_low.min())
    hi = max(3.0, 1.1 * prim.ci_high.max())
    order = list(features)[::-1]
    y = np.arange(len(order))
    for model, col, off, face, lab in (("unadjusted", c1, 0.17, "white", "Unadjusted"),
                                       (adjusted, c2, -0.17, c2, f"Adjusted for {adjust_label}")):
        t = prim[prim.model == model].set_index("feature").loc[order]
        ax.hlines(y + off, t.ci_low, t.ci_high, color=col, lw=2)
        ax.plot(t.hr_per_sd, y + off, "o", color=col, mfc=face, ms=6, mew=1.5, label=lab)
        for yi, p in zip(y + off, t.p):
            ax.text(hi * 1.05, yi, f"p={p:.2g}", va="center", fontsize=7.5,
                    color=ink if p < 0.05 else muted, fontweight="bold" if p < 0.05 else "normal")
    ax.axvline(1, color=muted, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(y, [features[f] for f in order])
    ax.set_xscale("log")
    ticks = [v for v in (0.125, 0.25, 0.5, 1, 2, 4, 8) if lo <= v <= hi]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Hazard ratio for death per SD, 95% interval")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
