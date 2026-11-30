"""Conformity score functions and registry for the Lab 2 simulation harness."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from aci_repro.harness.data import SimData

Array = NDArray[np.float64]


@dataclass
class ScoreResult:
    """Standard container returned by every registered score function.

    Attributes:
        betas: Sequence of conformal p-values / normalized scores in [0, 1] of length T.
            An error occurs at step t iff ``betas[t] < alpha_t``.
        raw_scores: Raw nonconformity scores before normalization (shape (T,)).
        meta: Optional metadata.
    """

    betas: list[float]
    raw_scores: Array | None = None
    meta: dict[str, Any] = field(default_factory=dict)


ScoreFn = Callable[..., ScoreResult]
SCORE_REGISTRY: dict[str, ScoreFn] = {}


def register_score(name: str) -> Callable[[ScoreFn], ScoreFn]:
    """Decorator to register a score function under ``SCORE_REGISTRY[name]``."""

    def decorator(fn: ScoreFn) -> ScoreFn:
        SCORE_REGISTRY[name] = fn
        return fn

    return decorator


@register_score("gaussian_cdf")
def score_gaussian_cdf(data: SimData, sd: float = 1.0) -> ScoreResult:
    """Exact Gaussian CDF score beta_t = 1 - Phi((y_t - y_hat_t) / sd) (Section 4.1)."""
    residual = data.y - (data.y_hat if data.y_hat is not None else 0.0)
    betas = (1.0 - norm.cdf(residual / sd)).tolist()
    return ScoreResult(betas=betas, raw_scores=residual, meta={"score": "gaussian_cdf", "sd": sd})


@register_score("abs_residual")
def score_abs_residual(data: SimData, window: int = 200, min_history: int = 20) -> ScoreResult:
    """Sliding-window empirical conformal p-value on |y_t - y_hat_t|.

    beta_t is the fraction of past ``window`` absolute residuals strictly larger than
    the current residual (with finite-sample smoothing so beta_t in (0, 1]).
    """
    y_hat = data.y_hat if data.y_hat is not None else np.zeros_like(data.y)
    residuals = np.abs(data.y - y_hat)
    T = len(residuals)
    betas: list[float] = []
    for t in range(T):
        start = max(0, t - window)
        hist = residuals[start:t]
        if len(hist) < min_history:
            betas.append(0.5)
        else:
            rank = float(np.sum(hist >= residuals[t]) + 1.0)
            betas.append(rank / (len(hist) + 1.0))
    return ScoreResult(
        betas=betas,
        raw_scores=residuals,
        meta={"score": "abs_residual", "window": window, "min_history": min_history},
    )
