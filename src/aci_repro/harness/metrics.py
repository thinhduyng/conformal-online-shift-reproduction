"""Evaluation metrics for the Lab 2 simulation harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from aci_repro.harness.data import SimData

Array = NDArray[np.float64]


def rolling_local_coverage(err: Array, window: int = 50) -> Array:
    """Centered rolling empirical coverage 1 - mean(err) over ``window`` steps."""
    T = len(err)
    out = np.full(T, np.nan, dtype=float)
    if window <= 0 or T < window:
        return out
    half = window // 2
    csum = np.concatenate(([0.0], np.cumsum(err, dtype=float)))
    for t in range(half - 1, T - half):
        out[t] = 1.0 - (csum[t + half + 1] - csum[t - half + 1]) / window
    return out


def local_coverage_error(err: Array, alpha: float, window: int) -> float:
    """Worst-window Local Coverage Error LCE_k (Bhatnagar et al., 2023, eq. 14).

    Computes ``max_{tau} |alpha - (1/k) * sum_{t=tau}^{tau+k-1} err_t|`` over all
    contiguous windows of length ``k = window``.

    Args:
        err: Binary miscoverage sequence of shape (T,).
        alpha: Target miscoverage level.
        window: Contiguous window length k.

    Returns:
        Maximum absolute local coverage error across all length-k windows, or
        ``nan`` if ``window <= 0`` or ``len(err) < window``.
    """
    err_arr = np.asarray(err, dtype=float)
    T = len(err_arr)
    if window <= 0 or T < window:
        return float("nan")
    csum = np.concatenate(([0.0], np.cumsum(err_arr, dtype=float)))
    rates = (csum[window:] - csum[:-window]) / float(window)
    return float(np.max(np.abs(rates - alpha)))


def oracle_gaussian_coverage(alphas: Array, mu: Array, sd: float = 1.0) -> Array:
    """Exact conditional coverage P(beta_t >= alpha_t | mu_t) under Y_t ~ N(mu_t, sd^2).

    Respects exact boundary conventions: ``alpha_t <= 0`` gives coverage 1.0 (infinite
    prediction set R) and ``alpha_t >= 1`` gives coverage 0.0 (empty set).
    """
    a = np.asarray(alphas, dtype=float)
    clipped = np.clip(a, 1e-12, 1.0 - 1e-12)
    cov = norm.cdf(norm.ppf(1.0 - clipped) - mu / sd)
    return np.where(a <= 0.0, 1.0, np.where(a >= 1.0, 0.0, cov))


def evaluate_trial(
    data: SimData,
    result: Mapping[str, Any],
    alpha: float,
    window: int = 50,
    sd: float = 1.0,
    eval_windows: Sequence[int] = (20, 100, 500),
    burn_in: int = 0,
    raw_scores: Array | None = None,
    score_bound: float | None = None,
) -> dict[str, Any]:
    """Compute summary and trajectory metrics for one simulation trial.

    Supports both level-space methods (``result["alphas"]`` present) and score-space
    methods (``result["alphas"] is None``, ``result["thresholds"]`` present).

    Args:
        data: Simulation data container (may carry ``mu`` and ``meta["shift_window"]``).
        result: Method output mapping containing ``err`` and optionally ``alphas``,
            ``thresholds``, and ``gamma_bar``.
        alpha: Target miscoverage level.
        window: Rolling window size for ``local_coverage`` trajectory metrics.
        sd: Noise standard deviation for ``oracle_gaussian_coverage``.
        eval_windows: Window sizes k for multi-scale ``lce_{k}`` metrics.
        burn_in: Leading steps dropped from ``data`` by the score function.
        raw_scores: Realized raw scores aligned with ``err`` (for bound exceedance).
        score_bound: Upper score bound D (e.g., for SAOCP), used to compute
            ``bound_exceed_rate``.

    Returns:
        Dictionary of scalar metrics and trajectory arrays for the trial.
    """
    err = np.asarray(result["err"], dtype=float)
    T_eval = len(err)

    raw_alphas = result.get("alphas")
    alphas: Array | None = np.asarray(raw_alphas, dtype=float) if raw_alphas is not None else None

    raw_thresholds = result.get("thresholds")
    thresholds: Array | None = (
        np.asarray(raw_thresholds, dtype=float) if raw_thresholds is not None else None
    )

    global_miscov = float(np.mean(err)) if T_eval else float("nan")
    global_cov = float(1.0 - global_miscov) if T_eval else float("nan")
    global_gap = float(abs(global_cov - (1.0 - alpha))) if T_eval else float("nan")

    lc = rolling_local_coverage(err, window=window)
    valid_lc = lc[~np.isnan(lc)]
    local_cov_mae = (
        float(np.mean(np.abs(valid_lc - (1.0 - alpha)))) if len(valid_lc) else float("nan")
    )
    local_cov_max_gap = (
        float(np.max(np.abs(valid_lc - (1.0 - alpha)))) if len(valid_lc) else float("nan")
    )

    out: dict[str, Any] = {
        "err": err,
        "local_coverage": lc,
        "global_coverage": global_cov,
        "global_miscoverage": global_miscov,
        "global_coverage_gap": global_gap,
        "local_coverage_mae": local_cov_mae,
        "local_coverage_max_gap": local_cov_max_gap,
    }

    # Multi-scale Local Coverage Error (W5)
    for k in eval_windows:
        out[f"lce_{int(k)}"] = local_coverage_error(err, alpha=alpha, window=int(k))

    # Degenerate set rates: infinite and empty prediction sets (W1)
    inf_mask: NDArray[np.bool_] | None = None
    empty_mask: NDArray[np.bool_] | None = None
    if alphas is not None:
        out["alphas"] = alphas
        out["mean_alpha"] = float(np.mean(alphas)) if len(alphas) else float("nan")
        inf_mask = alphas <= 0.0
        empty_mask = alphas >= 1.0
    elif thresholds is not None:
        inf_mask = np.isposinf(thresholds) | np.isnan(thresholds)
        empty_mask = (thresholds < 0.0) | np.isneginf(thresholds)

    if inf_mask is not None and empty_mask is not None:
        out["inf_rate"] = float(np.mean(inf_mask)) if T_eval else float("nan")
        out["empty_rate"] = float(np.mean(empty_mask)) if T_eval else float("nan")

    # Width / threshold metrics (W1 & W5)
    if thresholds is not None:
        out["thresholds"] = thresholds
        finite_q = thresholds[np.isfinite(thresholds)]
        out["median_finite_width"] = float(np.median(finite_q)) if len(finite_q) else float("nan")
        out["mean_finite_width"] = float(np.mean(finite_q)) if len(finite_q) else float("nan")

    # Optional shift / crisis window breakdown (W1)
    shift_window = data.meta.get("shift_window") if data.meta else None
    if shift_window is not None and len(shift_window) == 2:
        s0 = max(0, int(shift_window[0]) - burn_in)
        s1 = min(T_eval, int(shift_window[1]) - burn_in)
        if s1 > s0:
            sl = slice(s0, s1)
            shift_miscov = float(np.mean(err[sl]))
            shift_cov = 1.0 - shift_miscov
            out["shift_coverage"] = shift_cov
            out["shift_miscoverage"] = shift_miscov
            out["shift_coverage_gap"] = float(abs(shift_cov - (1.0 - alpha)))
            if inf_mask is not None and empty_mask is not None:
                out["shift_inf_rate"] = float(np.mean(inf_mask[sl]))
                out["shift_empty_rate"] = float(np.mean(empty_mask[sl]))
            if thresholds is not None:
                shift_finite = thresholds[sl][np.isfinite(thresholds[sl])]
                out["shift_median_finite_width"] = (
                    float(np.median(shift_finite)) if len(shift_finite) else float("nan")
                )

    # Score-bound exceedance rate for bounded-score methods like SAOCP (W5)
    if raw_scores is not None and score_bound is not None and len(raw_scores) > 0:
        out["bound_exceed_rate"] = float(
            np.mean(np.asarray(raw_scores, dtype=float) > float(score_bound))
        )

    # Exact Gaussian oracle coverage when latent mu and level-space alphas exist
    if data.mu is not None and alphas is not None:
        mu_aligned = data.mu[burn_in:] if burn_in > 0 else data.mu
        if len(mu_aligned) == len(alphas):
            true_cov = oracle_gaussian_coverage(alphas, mu_aligned, sd=sd)
            cov_gap = np.abs(true_cov - (1.0 - alpha))
            out["true_coverage"] = true_cov
            out["coverage_gap"] = cov_gap
            out["mean_oracle_gap"] = float(np.mean(cov_gap))
            out["max_oracle_gap"] = float(np.max(cov_gap))

    if result.get("gamma_bar") is not None:
        gamma_bar = np.asarray(result["gamma_bar"], dtype=float)
        out["gamma_bar"] = gamma_bar
        out["mean_gamma_bar"] = float(np.mean(gamma_bar))

    return out
