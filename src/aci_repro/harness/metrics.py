"""Evaluation metrics for the Lab 2 simulation harness."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from aci_repro.conformal_methods import Result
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


def oracle_gaussian_coverage(alphas: Array, mu: Array, sd: float = 1.0) -> Array:
    """Exact conditional coverage P(beta_t >= alpha_t | mu_t) under Y_t ~ N(mu_t, sd^2)."""
    clipped = np.clip(alphas, 1e-12, 1.0 - 1e-12)
    return norm.cdf(norm.ppf(1.0 - clipped) - mu / sd)


def evaluate_trial(
    data: SimData,
    result: Result,
    alpha: float,
    window: int = 50,
    sd: float = 1.0,
) -> dict[str, Any]:
    """Compute summary and trajectory metrics for one simulation trial."""
    alphas = np.asarray(result["alphas"], dtype=float)
    err = np.asarray(result["err"], dtype=float)

    global_cov = float(1.0 - np.mean(err))
    global_gap = float(abs(global_cov - (1.0 - alpha)))
    lc = rolling_local_coverage(err, window=window)
    valid_lc = lc[~np.isnan(lc)]
    local_cov_mae = float(np.mean(np.abs(valid_lc - (1.0 - alpha)))) if len(valid_lc) else float("nan")
    local_cov_max_gap = float(np.max(np.abs(valid_lc - (1.0 - alpha)))) if len(valid_lc) else float("nan")

    out: dict[str, Any] = {
        "alphas": alphas,
        "err": err,
        "local_coverage": lc,
        "global_coverage": global_cov,
        "global_coverage_gap": global_gap,
        "local_coverage_mae": local_cov_mae,
        "local_coverage_max_gap": local_cov_max_gap,
        "mean_alpha": float(np.mean(alphas)),
    }

    if data.mu is not None:
        true_cov = oracle_gaussian_coverage(alphas, data.mu, sd=sd)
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
