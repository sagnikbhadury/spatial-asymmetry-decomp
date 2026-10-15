"""asymmetry-decomp: directional coverage, signed asymmetry and the parallel-mediator decomposition.

Workflow: ``build_pair_table`` (cell table -> one row per image and pair),
``decompose_pair_table`` (every pair: total, abundance-mediated pathway,
organization-associated pathway, BY q-values), and the pair-level checks in
:mod:`asymmetry_decomp.inference` (mediator paths, specification sensitivity,
directional decompositions, the clustered simulation).
"""

from .core import (
    add_by_qvalues,
    asymmetry_metrics,
    build_pair_table,
    decompose_pair_table,
    encode_pathology,
    fit_pair_decomposition,
)
from .inference import (
    abundance_family,
    clustered_simulation,
    directional,
    mediator_paths,
    specification_sensitivity,
)

__version__ = "0.3.0"

__all__ = [
    "add_by_qvalues",
    "asymmetry_metrics",
    "build_pair_table",
    "decompose_pair_table",
    "encode_pathology",
    "fit_pair_decomposition",
    "abundance_family",
    "clustered_simulation",
    "directional",
    "mediator_paths",
    "specification_sensitivity",
]
