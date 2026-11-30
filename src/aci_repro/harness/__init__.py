"""Modular simulation harness for Lab 2 (data, score, method registries + W&B)."""

from aci_repro.harness.data import DATA_REGISTRY, SimData, register_data
from aci_repro.harness.method import METHOD_REGISTRY, register_method
from aci_repro.harness.metrics import evaluate_trial, oracle_gaussian_coverage, rolling_local_coverage
from aci_repro.harness.runner import ExperimentConfig, run_experiment, run_grid
from aci_repro.harness.score import SCORE_REGISTRY, ScoreResult, register_score

__all__ = [
    "DATA_REGISTRY",
    "SCORE_REGISTRY",
    "METHOD_REGISTRY",
    "SimData",
    "ScoreResult",
    "ExperimentConfig",
    "register_data",
    "register_score",
    "register_method",
    "run_experiment",
    "run_grid",
    "evaluate_trial",
    "rolling_local_coverage",
    "oracle_gaussian_coverage",
]
