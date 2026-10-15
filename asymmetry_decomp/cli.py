"""Command-line interface.

    asymmetry-decomp analyze --cells cells.csv --out results/

reads a cell table (columns pathology, patient, img, X, Y, type), computes the
directional coverages, signed asymmetry and symmetric coverage for every image
and unordered pair at the chosen radius, fits the parallel-mediator
decomposition for every pair with enough images per group (CR1
patient-clustered standard errors with a t_{G-1} reference, plug-in abundance
pathway with a patient bootstrap), adds Benjamini--Yekutieli q-values by
hypothesis family, and writes the result files described in the README.

    asymmetry-decomp inspect --pair-table results/pair_tables.csv --pair "A × B" --out results/inspect_AB

runs the pair-level checks the manuscript reports for one pair: mediator path
coefficients, specification sensitivity of the organization-associated
remainder, and the decomposition of each directional coverage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .core import build_pair_table, decompose_pair_table, encode_pathology
from .inference import directional, mediator_distribution, mediator_paths, specification_sensitivity


def _parse_pairs(text: str | None) -> list[tuple[str, str]] | None:
    if not text:
        return None
    pairs = []
    for item in text.split(";"):
        a, b = [s.strip() for s in item.split(",")]
        pairs.append((a, b))
    return pairs


def analyze(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(args.cells)
    cells = cells.dropna(subset=["pathology", "patient", "img", "X", "Y", "type"]).copy()
    cells["X"] = pd.to_numeric(cells["X"])
    cells["Y"] = pd.to_numeric(cells["Y"])
    cells = encode_pathology(cells)
    groups = sorted(cells["pathology_source"].unique().tolist())

    table = build_pair_table(cells, radius=args.radius, pairs=_parse_pairs(args.pairs))
    if table.empty:
        print("No pair found in the cell table")
        return
    table.to_csv(out / "pair_tables.csv", index=False)

    results = {}
    for outcome, name in (("asymmetry_signed", "signed_asymmetry"), ("coverage_symmetric", "symmetric_coverage")):
        res = decompose_pair_table(
            table, outcome=outcome, n_boot=args.bootstraps, cluster_column="patient", seed=args.seed,
            min_cells_per_type=args.min_cells_each if args.min_cells_each > 0 else None,
            min_observations_per_group=args.min_images_per_group, reference="t",
            abundance_estimate="plugin", exclude_degenerate=True,
        )
        res.to_csv(out / f"decomposition_{name}.csv", index=False)
        results[name] = res

    settings = {
        "cells": str(args.cells),
        "groups": {"0": groups[0], "1": groups[1]},
        "radius": args.radius,
        "min_cells_each": args.min_cells_each,
        "min_images_per_group": args.min_images_per_group,
        "bootstraps": args.bootstraps,
        "bootstrap_p_floor": 2.0 / (args.bootstraps + 1),
        "reference": "t_{G-1}, CR1 patient-clustered sandwich",
        "abundance_estimate": "plug-in product of path coefficients",
        "seed": args.seed,
        "pairs_in_table": int(table["cell_pair"].nunique()),
        "pairs_decomposed": {k: int(len(v)) for k, v in results.items()},
        "degenerate_pairs": {k: int(v["degenerate"].sum()) if len(v) else 0 for k, v in results.items()},
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2))

    res = results["signed_asymmetry"]
    print(f"Groups: 0 = {groups[0]}, 1 = {groups[1]}; contrasts are group 1 minus group 0")
    print(f"{settings['pairs_decomposed']['signed_asymmetry']} of {settings['pairs_in_table']} pairs had at least "
          f"{args.min_images_per_group} images per group; {settings['degenerate_pairs']['signed_asymmetry']} degenerate")
    if res.empty:
        return
    cols = ["cell_pair", "n_obs", "n_patients", "total_effect", "total_ci_low", "total_ci_high", "total_q_by",
            "abundance_component", "abundance_ci_low", "abundance_ci_high", "abundance_q_by",
            "abundance_adjusted_residual", "residual_ci_low", "residual_ci_high", "residual_q_by"]
    print("Signed asymmetry, sorted by total q-value:")
    print(res.sort_values("total_q_by")[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def inspect(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.pair_table)
    d = table[table["cell_pair"] == args.pair].reset_index(drop=True)
    if d.empty:
        raise SystemExit(f"pair {args.pair!r} not found; available: {sorted(table['cell_pair'].unique())[:10]} ...")
    if "pathology_source" not in d:
        d = encode_pathology(d)
    g0, g1 = (str(v) for v in sorted(d["pathology_source"].unique()))
    label = args.pair

    paths = pd.DataFrame([{"pair": label, **mediator_paths(d, n_boot=args.bootstraps, seed=args.seed)}])
    paths.to_csv(out / "mediator_paths.csv", index=False)
    dist = pd.DataFrame([{"pair": label, **r} for r in mediator_distribution(d, g0, g1)])
    dist.to_csv(out / "mediator_distribution.csv", index=False)
    spec = pd.DataFrame(specification_sensitivity(d, label, args.seed, n_boot=args.bootstraps, min_cells=args.min_cells_each or 10))
    spec.to_csv(out / "specification_sensitivity.csv", index=False)
    dirs = pd.DataFrame(directional(d, label, args.seed, n_boot=args.bootstraps))
    dirs.to_csv(out / "directional_decomposition.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Pair {label}: groups 0 = {g0}, 1 = {g1}; {len(d)} images, {d['patient'].nunique()} patients")
    print("Mediator paths:")
    print(paths.T.to_string(header=False, float_format=lambda v: f"{v:.4f}"))
    print("Specification sensitivity of the organization-associated remainder:")
    print(spec[["specification", "c_prime", "se", "p_t", "n_images", "n_patients"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Directional decompositions:")
    print(dirs[["outcome", "total", "total_p_t", "abundance_plugin", "abundance_ci_low", "abundance_ci_high", "organization", "organization_p_t"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="asymmetry-decomp", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="run the full pairwise analysis on a cell table")
    p.add_argument("--cells", required=True, help="CSV with columns pathology, patient, img, X, Y, type")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--radius", type=float, default=30.0, help="neighbourhood radius in coordinate units (default 30)")
    p.add_argument("--min-cells-each", type=int, default=0, help="minimum cells of each pair member per image (default 0: all images)")
    p.add_argument("--min-images-per-group", type=int, default=10, help="minimum images per group per pair (default 10)")
    p.add_argument("--bootstraps", type=int, default=999, help="patient bootstrap resamples; the two-sided p floor is 2/(B+1) (default 999)")
    p.add_argument("--pairs", default=None, help='restrict to pairs, e.g. "CD4 T cell,CD8 T cell;B cells,CD163+ macros"')
    p.add_argument("--seed", type=int, default=20260811)
    p.set_defaults(func=analyze)

    q = sub.add_parser("inspect", help="mediator paths, specification sensitivity and directional decompositions for one pair")
    q.add_argument("--pair-table", required=True, help="pair_tables.csv written by analyze")
    q.add_argument("--pair", required=True, help='pair label as in the table, e.g. "CD4 T cell × CD8 T cell"')
    q.add_argument("--out", required=True, help="output directory")
    q.add_argument("--bootstraps", type=int, default=1999)
    q.add_argument("--min-cells-each", type=int, default=10, help="threshold for the minimum-count subset row (default 10)")
    q.add_argument("--seed", type=int, default=20261014)
    q.set_defaults(func=inspect)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
