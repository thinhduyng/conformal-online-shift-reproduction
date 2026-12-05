"""Online conformal prediction method registry for the Lab 2 simulation harness.

Supports two method interfaces under a unified ``METHOD_REGISTRY``:
  1. **Level-space methods** (default, ``kind="level"``): accept ``(betas, alpha, ...)``
     and return a ``Result`` dict containing ``alphas`` and ``err``.
  2. **Score-space methods** (``kind="score"``): registered via
     ``@register_score_method``, accepting raw nonconformity scores ``s_t`` and
     outputting score thresholds ``q_t`` (either via a stateful ``ScoreMethod``
     implementing ``predict() -> float`` / ``update(s_t: float) -> None``, or via
     a batch function ``(scores, alpha, ...) -> dict``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from aci_repro.conformal_methods import METHODS as _CORE_METHODS
from aci_repro.conformal_methods import Result, aci

MethodKind = Literal["level", "score"]
MethodFn = Callable[..., Any]


@runtime_checkable
class ScoreMethod(Protocol):
    """Causal online interface for score-space conformal methods.

    At each step ``t``, the runner calls ``q_t = method.predict()``, evaluates
    ``err_t = int(s_t > q_t)``, and then reveals the realized raw score via
    ``method.update(s_t)``.
    """

    def predict(self) -> float:
        """Return the current score threshold ``q_t`` before observing ``s_t``."""
        ...

    def update(self, s_t: float) -> None:
        """Update internal state after observing the realized score ``s_t``."""
        ...


# Pre-populate from core conformal_methods so all existing algorithms work out of the box.
METHOD_REGISTRY: dict[str, MethodFn] = dict(_CORE_METHODS)
METHOD_KINDS: dict[str, MethodKind] = {name: "level" for name in _CORE_METHODS}


def get_method_kind(name: str) -> MethodKind:
    """Return ``"level"`` or ``"score"`` for a registered method name."""
    return METHOD_KINDS.get(name, "level")


def register_method(name: str) -> Callable[[MethodFn], MethodFn]:
    """Decorator to register a level-space online conformal method."""

    def decorator(fn: MethodFn) -> MethodFn:
        METHOD_REGISTRY[name] = fn
        METHOD_KINDS[name] = "level"
        return fn

    return decorator


def register_score_method(name: str) -> Callable[[MethodFn], MethodFn]:
    """Decorator to register a score-space method factory or batch function.

    The registered callable may either:
      - be a ``ScoreMethod`` class or factory function returning a ``ScoreMethod``
        instance (recommended; strictly enforces causal ``predict`` / ``update``), or
      - be a batch function accepting ``(scores, alpha, ...)`` and returning a
        result dict with ``"thresholds"`` and ``"err"``.
    """

    def decorator(fn: MethodFn) -> MethodFn:
        METHOD_REGISTRY[name] = fn
        METHOD_KINDS[name] = "score"
        return fn

    return decorator


def run_score_method(
    method: ScoreMethod,
    scores: Sequence[float] | NDArray[np.float64],
) -> dict[str, Any]:
    """Execute a stateful ``ScoreMethod`` causally over a sequence of raw scores.

    Args:
        method: Stateful object implementing ``predict() -> float`` and
            ``update(s_t: float) -> None``. May optionally expose
            ``get_diagnostics() -> dict`` returning ``weights``, ``gamma_bar``,
            or ``etas``.
        scores: Sequence of realized raw nonconformity scores ``s_t``.

    Returns:
        Result dictionary with keys ``alphas`` (``None``), ``thresholds``, ``err``,
        ``weights``, ``gamma_bar``, and ``etas``.
    """
    thresholds: list[float] = []
    err: list[int] = []
    for s in scores:
        s_val = float(s)
        q_t = float(method.predict())
        thresholds.append(q_t)
        err.append(int(s_val > q_t))
        method.update(s_val)

    diagnostics: dict[str, Any] = (
        method.get_diagnostics() if hasattr(method, "get_diagnostics") else {}
    )
    return {
        "alphas": None,
        "thresholds": thresholds,
        "err": err,
        "weights": diagnostics.get("weights"),
        "gamma_bar": diagnostics.get("gamma_bar"),
        "etas": diagnostics.get("etas"),
    }


@register_method("fixed_aci")
def fixed_aci(
    betas: list[float],
    alpha: float = 0.1,
    gamma: float = 0.05,
    alpha_start: float | None = None,
) -> Result:
    """Convenience wrapper for fixed step-size ACI with a default gamma=0.05."""
    return aci(betas=betas, alpha=alpha, gamma=gamma, alpha_start=alpha_start)
