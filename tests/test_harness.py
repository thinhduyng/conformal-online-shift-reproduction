"""Tests for the upgraded Lab 2 modular harness (level-space & score-space)."""

from __future__ import annotations

import numpy as np
import pytest

from aci_repro.harness import (
    DATA_REGISTRY,
    METHOD_KINDS,
    METHOD_REGISTRY,
    SCORE_REGISTRY,
    ExperimentConfig,
    ScoreMethod,
    ScoreResult,
    SimData,
    local_coverage_error,
    make_window_level_to_threshold,
    oracle_gaussian_coverage,
    register_data,
    register_score,
    register_score_method,
    run_experiment,
)
from aci_repro.lab2_strengths import run_strengths


def test_oracle_gaussian_coverage_exact_boundaries() -> None:
    alphas = np.array([-0.5, 0.0, 0.1, 1.0, 1.5])
    mu = np.array([5.0, 5.0, 0.0, -5.0, -5.0])
    cov = oracle_gaussian_coverage(alphas, mu, sd=1.0)
    assert cov[0] == 1.0
    assert cov[1] == 1.0
    assert np.isclose(cov[2], 0.9, atol=1e-6)
    assert cov[3] == 0.0
    assert cov[4] == 0.0


def test_local_coverage_error_exact() -> None:
    err = np.array([0, 0, 1, 1, 1, 0, 0, 0], dtype=float)
    # Worst window of length 3 is [1, 1, 1] -> rate 1.0, |1.0 - 0.1| = 0.9
    assert np.isclose(local_coverage_error(err, alpha=0.1, window=3), 0.9)
    # Window larger than series returns NaN
    assert np.isnan(local_coverage_error(err, alpha=0.1, window=20))


def test_level_space_backwards_compatibility_and_new_metrics() -> None:
    cfg = ExperimentConfig(
        data_name="jump",
        score_name="gaussian_cdf",
        method_name="dtaci",
        T=600,
        trials=2,
        alpha=0.1,
        seed=7,
        eval_windows=(20, 100),
        wandb_mode="disabled",
    )
    out = run_experiment(cfg)
    s = out["summary"]
    assert "global_coverage_mean" in s
    assert "mean_oracle_gap_mean" in s
    assert "local_coverage_mae_mean" in s
    assert "inf_rate_mean" in s
    assert "empty_rate_mean" in s
    assert "median_finite_width_mean" in s
    assert "lce_20_mean" in s
    assert "lce_100_mean" in s
    assert "mean_alphas" in out["curves"]
    assert "median_finite_thresholds" in out["curves"]
    assert "inf_rate" in out["curves"]


def test_score_space_protocol_burn_in_and_shift_window() -> None:
    data_key = "_test_shock_data"
    score_key = "_test_window_score"
    proto_method_key = "_test_qt_proto"
    batch_method_key = "_test_qt_batch"

    @register_data(data_key)
    def _gen_shock(T: int = 800, seed: int = 0) -> SimData:
        rng = np.random.default_rng(seed)
        y = np.abs(rng.normal(0.0, 1.0, size=T))
        y[500:620] = np.linspace(20.0, 40.0, 120)
        return SimData(y=y, mu=None, y_hat=np.zeros(T), meta={"shift_window": (500, 620)})

    @register_score(score_key)
    def _window_score(data: SimData, alpha: float = 0.1, window: int = 400) -> ScoreResult:
        s_all = np.abs(data.y - (data.y_hat if data.y_hat is not None else 0.0))
        betas = [float(np.mean(s_all[t - window : t] >= s_all[t])) for t in range(window, len(s_all))]
        scale = np.array([float(np.max(s_all[t - 20 : t])) for t in range(window, len(s_all))])
        q0 = float(np.quantile(s_all[:window], 1.0 - alpha))
        d_bound = float(np.quantile(s_all[:window], 0.99))
        return ScoreResult(
            betas=betas,
            raw_scores=s_all[window:],
            scale=scale,
            q0=q0,
            score_bound=d_bound,
            burn_in=window,
            level_to_threshold=make_window_level_to_threshold(s_all, window=window, burn_in=window),
            meta={"score": score_key},
        )

    class _SimpleQT:
        def __init__(self, alpha: float = 0.1, q0: float | None = None, step: float = 0.2) -> None:
            self.alpha = alpha
            self.q = 0.0 if q0 is None else float(q0)
            self.step = step

        def predict(self) -> float:
            return self.q

        def update(self, s_t: float) -> None:
            err = 1.0 if s_t > self.q else 0.0
            self.q += self.step * (err - self.alpha)

    assert isinstance(_SimpleQT(), ScoreMethod)
    register_score_method(proto_method_key)(_SimpleQT)

    @register_score_method(batch_method_key)
    def _batch_qt(scores: np.ndarray, alpha: float = 0.1, q0: float | None = None) -> dict:
        q = 0.0 if q0 is None else float(q0)
        thresholds: list[float] = []
        err: list[int] = []
        for s in scores:
            thresholds.append(q)
            e = int(float(s) > q)
            err.append(e)
            q += 0.2 * (e - alpha)
        return {"alphas": None, "thresholds": thresholds, "err": err}

    try:
        # 1. Level-space DtACI on the shock data should expose infinite sets during shift
        out_dtaci = run_experiment(
            ExperimentConfig(
                data_name=data_key,
                score_name=score_key,
                method_name="dtaci",
                T=800,
                trials=2,
                alpha=0.1,
                seed=0,
                eval_windows=(20, 50),
                wandb_mode="disabled",
            )
        )
        assert len(out_dtaci["trials"][0]["err"]) == 400
        assert out_dtaci["summary"]["shift_inf_rate_mean"] > 0.0
        assert "shift_median_finite_width_mean" in out_dtaci["summary"]
        assert "bound_exceed_rate_mean" in out_dtaci["summary"]

        # 2. Score-space protocol method produces 0% infinite sets and matches batch version
        out_proto = run_experiment(
            ExperimentConfig(
                data_name=data_key,
                score_name=score_key,
                method_name=proto_method_key,
                T=800,
                trials=2,
                alpha=0.1,
                seed=0,
                eval_windows=(20, 50),
                wandb_mode="disabled",
            )
        )
        out_batch = run_experiment(
            ExperimentConfig(
                data_name=data_key,
                score_name=score_key,
                method_name=batch_method_key,
                T=800,
                trials=2,
                alpha=0.1,
                seed=0,
                eval_windows=(20, 50),
                wandb_mode="disabled",
            )
        )
        assert out_proto["summary"]["inf_rate_mean"] == 0.0
        assert out_proto["summary"]["shift_inf_rate_mean"] == 0.0
        assert "mean_alphas" not in out_proto["curves"]
        assert np.allclose(
            out_proto["trials"][0]["thresholds"], out_batch["trials"][0]["thresholds"]
        )
        assert np.array_equal(out_proto["trials"][0]["err"], out_batch["trials"][0]["err"])
    finally:
        DATA_REGISTRY.pop(data_key, None)
        SCORE_REGISTRY.pop(score_key, None)
        METHOD_REGISTRY.pop(proto_method_key, None)
        METHOD_KINDS.pop(proto_method_key, None)
        METHOD_REGISTRY.pop(batch_method_key, None)
        METHOD_KINDS.pop(batch_method_key, None)


def test_lab2_strengths_smoke() -> None:
    outs = run_strengths(T=300, trials=1, seed=42, wandb_mode="disabled")
    assert len(outs) == 12
    for out in outs:
        assert 0.0 <= out["summary"]["global_coverage_mean"] <= 1.0
        assert "lce_20_mean" in out["summary"]
