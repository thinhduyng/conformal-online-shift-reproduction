"""Score-space online conformal prediction methods (quantile tracking & PID fixes).

All methods here implement the causal ``ScoreMethod`` protocol (``predict() -> float``
and ``update(s_t: float) -> None``) so they can be registered in the simulation harness
via ``@register_score_method`` and evaluated on the exact same threshold/coverage
metrics as level-space methods.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aci_repro.conformal_methods import GAMMAS, dtaci_default_eta
from aci_repro.harness.method import register_score_method

Array = NDArray[np.float64]


def qpinball_loss(s: float, q: Array | float, alpha: float) -> Any:
    """Pinball loss for the (1 - alpha) quantile of a nonconformity score s."""
    d = s - q
    return (1.0 - alpha) * np.maximum(d, 0.0) + alpha * np.maximum(-d, 0.0)


def _trailing_scale(
    step: int,
    scale: Array | None,
    history: deque[float],
    fallback: float,
) -> float:
    """Return strictly causal trailing score scale B_hat_t > 0 for step t."""
    if scale is not None and step < len(scale):
        val = float(scale[step])
    elif history:
        val = max(history)
    else:
        val = fallback
    return max(val, 1e-12)


@register_score_method("quantile_tracking")
class QuantileTracker:
    """Conformal PID quantile tracker (P-control; Angelopoulos et al., 2023, §2.1).

    Updates a finite score threshold directly on the score scale:
        q_{t+1} = q_t + lr * B_hat_t * (err_t - alpha),   err_t = 1{s_t > q_t}

    Args:
        alpha: Target miscoverage level.
        lr: Step-size multiplier relative to trailing scale B_hat_t (default 0.1).
        q0: Initial score threshold.
        scale: Optional precomputed causal trailing scale array B_hat_t.
        scale_window: Lookback window if computing B_hat_t internally from history.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        lr: float = 0.1,
        q0: float | None = None,
        scale: Array | None = None,
        scale_window: int = 100,
    ) -> None:
        self.alpha = float(alpha)
        self.lr = float(lr)
        self.q = 0.0 if q0 is None else float(q0)
        self.scale = None if scale is None else np.asarray(scale, dtype=float)
        self._history: deque[float] = deque(maxlen=max(1, int(scale_window)))
        self._fallback = max(abs(self.q), 1e-6)
        self._t = 0

    def predict(self) -> float:
        """Return the current finite score threshold q_t."""
        return self.q

    def update(self, s_t: float) -> None:
        """Apply quantile-tracking gradient step using realized score s_t."""
        b_hat = _trailing_scale(self._t, self.scale, self._history, self._fallback)
        err = 1.0 if s_t > self.q else 0.0
        self.q += self.lr * b_hat * (err - self.alpha)
        self._history.append(float(s_t))
        self._t += 1


@register_score_method("dtaci_qt")
class DtACIQuantileTracker:
    """DtACI meta-learner running quantile-tracking experts in score space.

    Preserves DtACI's candidate step-size grid, exponential weighting on pinball
    loss, and fixed-share mixing (sigma = 1 / (2*I)), while replacing each ACI
    level expert with a score-space quantile tracker:
        q^i_{t+1} = q^i_t + gamma_i * B_hat_t * (err^i_t - alpha)
    and weighting experts using scale-normalized score pinball loss
    ``qpinball_loss(s_t / B_hat_t, q^i_t / B_hat_t, alpha)``.

    Args:
        alpha: Target miscoverage level.
        gammas: Candidate step-size multipliers (default paper grid).
        I: Target local interval length for setting sigma and eta (default 500).
        sigma: Optional fixed-share mixing weight override.
        eta: Optional exponential-weight learning rate override.
        q0: Initial score threshold shared by all experts.
        scale: Optional precomputed causal trailing scale array B_hat_t.
        scale_window: Lookback window if computing B_hat_t internally.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gammas: list[float] | Array = GAMMAS,
        I: int = 500,
        sigma: float | None = None,
        eta: float | None = None,
        q0: float | None = None,
        scale: Array | None = None,
        scale_window: int = 100,
    ) -> None:
        self.alpha = float(alpha)
        self.gammas = np.asarray(gammas, dtype=float)
        self.k = len(self.gammas)
        self.sigma = 1.0 / (2.0 * I) if sigma is None else float(sigma)
        self.eta = dtaci_default_eta(self.alpha, self.k, I) if eta is None else float(eta)
        init_q = 0.0 if q0 is None else float(q0)
        self.q_i = np.full(self.k, init_q, dtype=float)
        self.w = np.ones(self.k, dtype=float) / self.k
        self.scale = None if scale is None else np.asarray(scale, dtype=float)
        self._history: deque[float] = deque(maxlen=max(1, int(scale_window)))
        self._fallback = max(abs(init_q), 1e-6)
        self._t = 0
        self._weights_log: list[list[float]] = []
        self._gamma_bar_log: list[float] = []

    def predict(self) -> float:
        """Return the weighted-average score threshold q_t = sum_i p^i_t q^i_t."""
        p = self.w / float(np.sum(self.w))
        return float(p @ self.q_i)

    def update(self, s_t: float) -> None:
        """Update expert weights via normalized pinball loss and advance each expert."""
        b_hat = _trailing_scale(self._t, self.scale, self._history, self._fallback)
        p = self.w / float(np.sum(self.w))
        self._weights_log.append(p.tolist())
        self._gamma_bar_log.append(float(p @ self.gammas))

        losses = qpinball_loss(s_t / b_hat, self.q_i / b_hat, self.alpha)
        # Shift by min loss for numerical stability when s_t / b_hat is very large
        shifted = losses - float(np.min(losses))
        w_bar = self.w * np.exp(-self.eta * shifted)
        w_sum = float(np.sum(w_bar))
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            w_bar = np.ones(self.k, dtype=float)
            w_sum = float(self.k)
        w_next = (1.0 - self.sigma) * w_bar + self.sigma * w_sum / self.k
        self.w = w_next / float(np.sum(w_next))

        err_i = (s_t > self.q_i).astype(float)
        self.q_i = self.q_i + self.gammas * b_hat * (err_i - self.alpha)

        self._history.append(float(s_t))
        self._t += 1

    def get_diagnostics(self) -> dict[str, Any]:
        """Return logged expert weights and effective step-size trajectory."""
        return {
            "weights": self._weights_log,
            "gamma_bar": self._gamma_bar_log,
        }


@register_score_method("dtaci_qt_pid")
class DtACIQuantileTrackerPID:
    """DtACI-QT augmented with Conformal PID's saturating tangent integrator.

    Adds a bounded, non-linear integral correction r_t(sum_{s < t} (err_s - alpha))
    on top of DtACI-QT's threshold prediction (Angelopoulos et al., 2023, §2.2):
        q_t^{out} = q_t^{QT} + K_i * B_hat_t * tan(clip(E_t / (C_sat * h(t)), -max_a, max_a))
    where E_t is the cumulative (or discounted) miscoverage error sum and
    h(t) = (t + 1) / log(t + 2) matches Proposition 2's sublinear saturation rate.
    Clipping the tangent argument strictly inside (-pi/2, pi/2) guarantees 0%
    infinite prediction sets while rapidly boosting q_t during shock onsets.

    Args:
        alpha: Target miscoverage level.
        gammas: Candidate step-size multipliers for the inner DtACI-QT tracker.
        I: Target local interval length for the inner DtACI-QT tracker.
        k_i: Integral gain multiplier relative to B_hat_t (default 0.25).
        c_sat: Saturation constant controlling how quickly tangent ramps up (default 0.15).
        error_decay: Exponential decay factor in (0, 1] on the error accumulator so
            recent crisis runs trigger fast correction without permanent drift
            (default 0.98; set 1.0 for pure undiscounted cumulative sum).
        max_angle: Maximum |angle| passed to tan(), strictly < pi/2 (default 1.35).
        q0: Initial score threshold.
        scale: Optional precomputed causal trailing scale array B_hat_t.
        scale_window: Lookback window if computing B_hat_t internally.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gammas: list[float] | Array = GAMMAS,
        I: int = 500,
        k_i: float = 0.25,
        c_sat: float = 0.15,
        error_decay: float = 0.98,
        max_angle: float = 1.35,
        q0: float | None = None,
        scale: Array | None = None,
        scale_window: int = 100,
    ) -> None:
        self.alpha = float(alpha)
        self.k_i = float(k_i)
        self.c_sat = float(c_sat)
        self.error_decay = float(error_decay)
        self.max_angle = min(float(max_angle), 0.49 * math.pi)
        self.base = DtACIQuantileTracker(
            alpha=alpha,
            gammas=gammas,
            I=I,
            q0=q0,
            scale=scale,
            scale_window=scale_window,
        )
        self._err_sum = 0.0
        self._eff_n = 0.0
        self._last_q_out = 0.0 if q0 is None else float(q0)

    def _integrator_term(self) -> float:
        b_hat = _trailing_scale(
            self.base._t, self.base.scale, self.base._history, self.base._fallback
        )
        denom = self.c_sat * max(self._eff_n, 1.0)
        angle = self._err_sum / denom
        angle_clipped = max(-self.max_angle, min(self.max_angle, angle))
        return self.k_i * b_hat * math.tan(angle_clipped)

    def predict(self) -> float:
        """Return DtACI-QT threshold plus the saturating integrator correction."""
        self._last_q_out = self.base.predict() + self._integrator_term()
        return self._last_q_out

    def update(self, s_t: float) -> None:
        """Update both the outer error integrator and the inner DtACI-QT tracker."""
        err_out = 1.0 if s_t > self._last_q_out else 0.0
        self._err_sum = self.error_decay * self._err_sum + (err_out - self.alpha)
        self._eff_n = self.error_decay * self._eff_n + 1.0
        self.base.update(s_t)

    def get_diagnostics(self) -> dict[str, Any]:
        """Delegate weight/gamma_bar diagnostics to the inner DtACI-QT tracker."""
        return self.base.get_diagnostics()
