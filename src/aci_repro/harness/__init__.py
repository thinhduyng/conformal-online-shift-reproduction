"""Modular simulation harness for Lab 2 (data, score, method registries + W&B)."""

from aci_repro.harness.data import DATA_REGISTRY, SimData, register_data
from aci_repro.harness.method import (
    METHOD_KINDS,
    METHOD_REGISTRY,
    ScoreMethod,
    get_method_kind,
    register_method,
    register_score_method,
    run_score_method,
)
from aci_repro.harness.metrics import (
    evaluate_trial,
    local_coverage_error,
    oracle_gaussian_coverage,
    rolling_local_coverage,
)
from aci_repro.harness.runner import ExperimentConfig, run_experiment, run_grid
from aci_repro.harness.score import (
    SCORE_REGISTRY,
    ScoreResult,
    make_window_level_to_threshold,
    register_score,
)
import aci_repro.score_methods  # noqa: F401  # registers score-space methods

__all__ = [
    "DATA_REGISTRY",
    "SCORE_REGISTRY",
    "METHOD_REGISTRY",
    "METHOD_KINDS",
    "SimData",
    "ScoreResult",
    "ScoreMethod",
    "ExperimentConfig",
    "register_data",
    "register_score",
    "register_method",
    "register_score_method",
    "get_method_kind",
    "run_score_method",
    "make_window_level_to_threshold",
    "run_experiment",
    "run_grid",
    "evaluate_trial",
    "rolling_local_coverage",
    "local_coverage_error",
    "oracle_gaussian_coverage",
]
