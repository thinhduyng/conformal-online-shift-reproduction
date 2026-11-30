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
