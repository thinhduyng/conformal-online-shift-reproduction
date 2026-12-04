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
        betas: Sequence of conformal p-values / normalized scores in [0, 1] of length T_eval.
            For level-space methods, an error occurs at step t iff ``betas[t] < alpha_t``.
        raw_scores: Raw nonconformity scores aligned with ``betas`` (shape (T_eval,)).
        scale: Optional trailing score scale B_hat_t (shape (T_eval,)) for score-space
            quantile-tracking methods (e.g., Conformal PID / DtACI-QT).
        q0: Optional initial score threshold (e.g., burn-in (1 - alpha)-quantile).
        score_bound: Optional upper bound D on scores for score-space methods (e.g., SAOCP).
        burn_in: Number of leading steps dropped from ``SimData`` to construct calibration
            history. Used to align ``SimData.mu`` and ``SimData.meta["shift_window"]``.
        level_to_threshold: Optional callable mapping an array of miscoverage levels
            ``alphas`` (shape (T_eval,)) to score-space thresholds ``q_t`` (shape (T_eval,)),
            returning ``np.inf`` when ``alpha_t <= 0``.
        meta: Optional metadata.
    """

    betas: list[float]
    raw_scores: Array | None = None
    scale: Array | None = None
    q0: float | None = None
    score_bound: float | None = None
    burn_in: int = 0
    level_to_threshold: Callable[[Array], Array] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.raw_scores is not None:
            self.raw_scores = np.asarray(self.raw_scores, dtype=float)
        if self.scale is not None:
            self.scale = np.asarray(self.scale, dtype=float)


ScoreFn = Callable[..., ScoreResult]
SCORE_REGISTRY: dict[str, ScoreFn] = {}


def register_score(name: str) -> Callable[[ScoreFn], ScoreFn]:
    """Decorator to register a score function under ``SCORE_REGISTRY[name]``."""

    def decorator(fn: ScoreFn) -> ScoreFn:
        SCORE_REGISTRY[name] = fn
        return fn

    return decorator


def make_window_level_to_threshold(
    all_scores: Array,
    window: int,
    burn_in: int = 0,
    min_history: int = 1,
    quantile_method: str = "higher",
) -> Callable[[Array], Array]:
    """Build a mapper from miscoverage levels alpha_t to empirical window quantiles q_t.

    Follows Gibbs & Candes (2024) Section 2.1:
      - ``alpha_t <= 0`` -> ``np.inf`` (infinite prediction set R)
      - ``alpha_t >= 1`` -> ``0.0`` (empty/zero-radius set for nonnegative scores)
      - ``0 < alpha_t < 1`` -> ``Quantile(1 - alpha_t, all_scores[max(0, t - window):t])``

    Args:
        all_scores: Full raw score array including any leading burn-in history.
        window: Rolling calibration lookback size r.
        burn_in: Number of leading steps dropped when constructing betas/eval scores.
        min_history: Minimum past scores required before computing empirical quantiles.
        quantile_method: NumPy quantile method (default ``"higher"``).

    Returns:
        Callable taking ``alphas`` of length ``len(all_scores) - burn_in`` and returning
        an array of score thresholds ``q_t`` of the same length.
    """
    scores_arr = np.asarray(all_scores, dtype=float)
    n_eval = len(scores_arr) - burn_in

    def _map(alphas: Array) -> Array:
        a_arr = np.asarray(alphas, dtype=float)
        if len(a_arr) != n_eval:
            raise ValueError(f"Expected {n_eval} alphas, got {len(a_arr)}")
        out = np.empty(n_eval, dtype=float)
        for i, a in enumerate(a_arr):
            if a <= 0.0:
                out[i] = np.inf
            elif a >= 1.0:
                out[i] = 0.0
            else:
                t = burn_in + i
                hist = scores_arr[max(0, t - window) : t]
                if len(hist) < min_history:
                    out[i] = np.nan
                else:
                    out[i] = float(np.quantile(hist, 1.0 - a, method=quantile_method))
        return out

    return _map


@register_score("gaussian_cdf")
def score_gaussian_cdf(data: SimData, sd: float = 1.0) -> ScoreResult:
    """Exact Gaussian CDF score beta_t = 1 - Phi((y_t - y_hat_t) / sd) (Section 4.1)."""
    residual = data.y - (data.y_hat if data.y_hat is not None else 0.0)
    betas = (1.0 - norm.cdf(residual / sd)).tolist()

    def _level_to_threshold(alphas: Array) -> Array:
        a = np.asarray(alphas, dtype=float)
        clipped = np.clip(1.0 - a, 1e-12, 1.0 - 1e-12)
        q = norm.ppf(clipped) * sd
        return np.where(a <= 0.0, np.inf, np.where(a >= 1.0, -np.inf, q))

    return ScoreResult(
        betas=betas,
        raw_scores=residual,
        level_to_threshold=_level_to_threshold,
        meta={"score": "gaussian_cdf", "sd": sd},
    )


@register_score("abs_residual")
def score_abs_residual(
    data: SimData,
    window: int = 200,
    min_history: int = 20,
    scale_window: int = 100,
) -> ScoreResult:
    """Sliding-window empirical conformal p-value on |y_t - y_hat_t|.

    beta_t is the fraction of past ``window`` absolute residuals >= the current residual
    (with finite-sample smoothing so beta_t in (0, 1]). Also exposes trailing score
    scale B_hat_t and a level-to-threshold quantile mapper for width evaluation.
    """
    y_hat = data.y_hat if data.y_hat is not None else np.zeros_like(data.y)
    residuals = np.abs(data.y - y_hat)
    T = len(residuals)
    betas: list[float] = []
    scale = np.empty(T, dtype=float)
    fallback_scale = float(np.max(residuals[: max(1, min_history)])) if T > 0 else 1.0
    for t in range(T):
        start = max(0, t - window)
        hist = residuals[start:t]
        if len(hist) < min_history:
            betas.append(0.5)
        else:
            rank = float(np.sum(hist >= residuals[t]) + 1.0)
            betas.append(rank / (len(hist) + 1.0))

        s_hist = residuals[max(0, t - scale_window) : t]
        scale[t] = float(np.max(s_hist)) if len(s_hist) > 0 else max(fallback_scale, 1e-12)

    q0 = float(np.quantile(residuals[: max(1, min_history)], 0.9)) if T > 0 else 0.0
    score_bound = float(np.quantile(residuals[: max(1, min_history)], 0.99)) if T > 0 else 1.0
    return ScoreResult(
        betas=betas,
        raw_scores=residuals,
        scale=scale,
        q0=q0,
        score_bound=max(score_bound, 1e-12),
        burn_in=0,
        level_to_threshold=make_window_level_to_threshold(
            residuals, window=window, burn_in=0, min_history=min_history
        ),
        meta={
            "score": "abs_residual",
            "window": window,
            "min_history": min_history,
            "scale_window": scale_window,
        },
    )


def _build_windowed_score_result(
    all_scores: Array,
    alpha: float,
    window: int,
    scale_window: int,
    score_name: str,
) -> ScoreResult:
    """Build exact empirical window betas, trailing scale B_hat_t, and threshold mapper."""
    scores = np.asarray(all_scores, dtype=float)
    T = len(scores)
    if T <= window:
        raise ValueError(f"Series length ({T}) must exceed calibration window ({window}).")

    burn_in = int(window)
    n_eval = T - burn_in
    betas: list[float] = []
    scale = np.empty(n_eval, dtype=float)
    for i in range(n_eval):
        t = burn_in + i
        hist = scores[t - window : t]
        # Exact empirical p-value (no +1 smoothing): hits 0.0 when S_t > max(hist)
        betas.append(float(np.mean(hist >= scores[t])))
        s_hist = scores[max(0, t - scale_window) : t]
        scale[i] = max(float(np.max(s_hist)), 1e-12)

    q0 = float(np.quantile(scores[:burn_in], 1.0 - alpha))
    score_bound = max(float(np.quantile(scores[:burn_in], 0.99)), 1e-12)
    return ScoreResult(
        betas=betas,
        raw_scores=scores[burn_in:],
        scale=scale,
        q0=q0,
        score_bound=score_bound,
        burn_in=burn_in,
        level_to_threshold=make_window_level_to_threshold(
            scores, window=window, burn_in=burn_in, quantile_method="higher"
        ),
        meta={
            "score": score_name,
            "window": window,
            "scale_window": scale_window,
        },
    )


@register_score("volatility_unnormalized")
def score_volatility_unnormalized(
    data: SimData,
    alpha: float = 0.1,
    window: int = 1250,
    scale_window: int = 100,
) -> ScoreResult:
    """Unnormalized volatility score S_t = |V_t - sigma_hat_t^2| with rolling window r=1250."""
    y_hat = data.y_hat if data.y_hat is not None else np.zeros_like(data.y)
    all_scores = np.abs(data.y - y_hat)
    return _build_windowed_score_result(
        all_scores,
        alpha=alpha,
        window=window,
        scale_window=scale_window,
        score_name="volatility_unnormalized",
    )


@register_score("volatility_normalized")
def score_volatility_normalized(
    data: SimData,
    alpha: float = 0.1,
    window: int = 1250,
    scale_window: int = 100,
) -> ScoreResult:
    """Normalized volatility score S_t = |V_t - sigma_hat_t^2| / sigma_hat_t^2 (control)."""
    y_hat = data.y_hat if data.y_hat is not None else np.ones_like(data.y)
    denom = np.maximum(y_hat, 1e-12)
    all_scores = np.abs(data.y - y_hat) / denom
    return _build_windowed_score_result(
        all_scores,
        alpha=alpha,
        window=window,
        scale_window=scale_window,
        score_name="volatility_normalized",
    )
