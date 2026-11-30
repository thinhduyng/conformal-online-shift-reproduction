"""Online conformal prediction method registry for the Lab 2 simulation harness."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from aci_repro.conformal_methods import METHODS as _CORE_METHODS
from aci_repro.conformal_methods import Result, aci

MethodFn = Callable[..., Result]

# Pre-populate from core conformal_methods so all existing algorithms work out of the box.
METHOD_REGISTRY: dict[str, MethodFn] = dict(_CORE_METHODS)


def register_method(name: str) -> Callable[[MethodFn], MethodFn]:
    """Decorator to register an online conformal method under ``METHOD_REGISTRY[name]``."""

    def decorator(fn: MethodFn) -> MethodFn:
        METHOD_REGISTRY[name] = fn
        return fn

    return decorator


@register_method("fixed_aci")
def fixed_aci(
    betas: list[float],
    alpha: float = 0.1,
    gamma: float = 0.05,
    alpha_start: float | None = None,
) -> Result:
    """Convenience wrapper for fixed step-size ACI with a default gamma=0.05."""
    return aci(betas=betas, alpha=alpha, gamma=gamma, alpha_start=alpha_start)
