"""Data generators and registry for the Lab 2 simulation harness."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass
class SimData:
    """Standard container returned by every registered data generator.

    Attributes:
        y: Observed target sequence of shape (T,).
        mu: Latent location / shift trajectory of shape (T,), or None if unknown.
        y_hat: Point predictions of shape (T,), defaults to zeros when omitted.
        meta: Optional metadata (e.g., regime parameters, oracle quantities).
    """

    y: Array
    mu: Array | None = None
    y_hat: Array | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.y = np.asarray(self.y, dtype=float)
        if self.mu is not None:
            self.mu = np.asarray(self.mu, dtype=float)
        if self.y_hat is None:
            self.y_hat = np.zeros_like(self.y)
        else:
            self.y_hat = np.asarray(self.y_hat, dtype=float)


DataFn = Callable[..., SimData]
DATA_REGISTRY: dict[str, DataFn] = {}


def register_data(name: str) -> Callable[[DataFn], DataFn]:
    """Decorator to register a data generator under ``DATA_REGISTRY[name]``."""

    def decorator(fn: DataFn) -> DataFn:
        DATA_REGISTRY[name] = fn
        return fn

    return decorator


@register_data("stationary")
def generate_stationary(T: int = 6000, seed: int = 0, sd: float = 1.0) -> SimData:
    """Stationary i.i.d. N(0, sd^2) stream (Section 4.1 baseline)."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(T, dtype=float)
    y = rng.normal(mu, sd)
    return SimData(y=y, mu=mu, meta={"regime": "stationary", "sd": sd})


@register_data("smooth")
def generate_smooth(
    T: int = 6000,
    seed: int = 0,
    shift_sd: float = 0.006,
    noise_sd: float = 1.0,
) -> SimData:
    """Smoothly drifting mean shift mu_t (Section 4.1)."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, shift_sd, size=T)
    mu = np.zeros(T, dtype=float)
    prev = 0.0
    for t in range(T - 1):
        mu[t + 1] = mu[t] + 0.5 * (mu[t] - prev) + 0.5 * eps[t]
        prev = mu[t]
    y = rng.normal(mu, noise_sd)
    return SimData(
        y=y,
        mu=mu,
        meta={"regime": "smooth", "shift_sd": shift_sd, "noise_sd": noise_sd},
    )


@register_data("jump")
def generate_jump(
    T: int = 6000,
    seed: int = 0,
    small: float = 0.075,
    large: float = 1.5,
    period: int = 500,
    noise_sd: float = 1.0,
) -> SimData:
    """Piecewise-constant abrupt mean jumps (Section 4.1)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    sign = np.where((t // period) % 2 == 0, 1.0, -1.0)
    size = np.where((t >= T // 3) & (t < 2 * T // 3), large, small)
    mu = sign * size
    y = rng.normal(mu, noise_sd)
    return SimData(
        y=y,
        mu=mu,
        meta={
            "regime": "jump",
            "small": small,
            "large": large,
            "period": period,
            "noise_sd": noise_sd,
        },
    )


@register_data("garch_crisis")
def generate_garch_crisis(
    T: int = 5000,
    seed: int = 0,
    crisis_start: int = 2500,
    crisis_end: int = 2800,
    mult: float = 4.0,
    omega: float = 1e-6,
    tau: float = 0.08,
    lam_garch: float = 0.9,
    ewma_lam: float = 0.94,
) -> SimData:
    """Simulated GARCH(1,1) volatility stream with an abrupt crisis shock.

    Generates daily returns from a GARCH(1,1) process, multiplies observed returns by
    ``mult`` inside ``[crisis_start, crisis_end)``, and produces causal EWMA variance
    forecasts ``y_hat`` for the realized squared-return target ``y = R_t^2``.
    """
    rng = np.random.default_rng(seed)
    s2 = np.empty(T, dtype=float)
    returns = np.empty(T, dtype=float)
    z = np.empty(T, dtype=float)
    s2[0] = omega / max(1.0 - tau - lam_garch, 1e-6)
    for t in range(T):
        if t > 0:
            s2[t] = omega + tau * (z[t - 1] ** 2) + lam_garch * s2[t - 1]
        z[t] = np.sqrt(s2[t]) * rng.normal()
        returns[t] = z[t] * (mult if crisis_start <= t < crisis_end else 1.0)

    realized_var = returns**2
    pred = np.empty(T, dtype=float)
    ewma = float(np.mean(realized_var[: min(50, T)]))
    for t in range(T):
        pred[t] = ewma
        ewma = ewma_lam * ewma + (1.0 - ewma_lam) * realized_var[t]

    return SimData(
        y=realized_var,
        mu=None,
        y_hat=pred,
        meta={
            "regime": "garch_crisis",
            "shift_window": (int(crisis_start), int(crisis_end)),
            "mult": float(mult),
            "ewma_lam": float(ewma_lam),
        },
    )


@register_data("stock_volatility")
def generate_stock_volatility(
    stock: str = "Fannie Mae",
    crisis_dates: tuple[str, str] | None = ("2008-01-01", "2009-06-30"),
) -> SimData:
    """Real stock realized volatility & rolling GARCH(1,1) forecasts from cache.

    Loads cached ``cache/{stock}_garch.npz`` via ``aci_repro.garch_pipeline.process_stock``.
    Optionally marks a date range (default: 2008 financial crisis) as ``shift_window``.
    """
    from aci_repro.garch_pipeline import process_stock

    cached = process_stock(stock, force_recompute=False)
    v_realized = np.asarray(cached["v_realized"], dtype=float)
    sigma_sq = np.asarray(cached["sigma_sq"], dtype=float)
    dates = np.asarray(cached["beta_dates"])

    meta: dict[str, Any] = {
        "regime": "stock_volatility",
        "stock": stock,
        "dates": dates,
    }
    if crisis_dates is not None and len(dates) > 0:
        d0 = np.datetime64(crisis_dates[0])
        d1 = np.datetime64(crisis_dates[1])
        idx = np.where((dates >= d0) & (dates <= d1))[0]
        if len(idx) > 0:
            meta["shift_window"] = (int(idx[0]), int(idx[-1]) + 1)

    return SimData(y=v_realized, mu=None, y_hat=sigma_sq, meta=meta)
