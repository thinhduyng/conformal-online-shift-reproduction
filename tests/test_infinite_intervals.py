"""Tests for infinite-interval crisis behavior and score-space quantile-tracking fixes."""

from __future__ import annotations

from aci_repro.harness import ExperimentConfig, run_experiment
from aci_repro.infinite_intervals import paired_median_width_ratio
from aci_repro.paths import CACHE


def test_simulated_garch_crisis_exposes_infinite_intervals_and_fixes_them() -> None:
    base_kw = dict(
        data_name="garch_crisis",
        score_name="volatility_unnormalized",
        T=2500,
        trials=2,
        alpha=0.1,
        seed=0,
        window=100,
        eval_windows=(20, 100),
        data_kwargs={"crisis_start": 1600, "crisis_end": 1850, "mult": 4.0},
        score_kwargs={"window": 600, "scale_window": 100},
        wandb_mode="disabled",
    )
    out_dtaci = run_experiment(ExperimentConfig(method_name="dtaci", **base_kw))
    out_qt = run_experiment(ExperimentConfig(method_name="dtaci_qt", **base_kw))
    out_p = run_experiment(ExperimentConfig(method_name="quantile_tracking", **base_kw))
    out_pid = run_experiment(ExperimentConfig(method_name="dtaci_qt_pid", **base_kw))

    # Level-space DtACI outputs infinite intervals during the crisis
    assert out_dtaci["summary"]["shift_inf_rate_mean"] > 0.05

    # Score-space fixes return 0% infinite intervals with healthy global coverage
    for out in (out_qt, out_p, out_pid):
        assert out["summary"]["inf_rate_mean"] == 0.0
        assert out["summary"]["shift_inf_rate_mean"] == 0.0
        assert 0.84 <= out["summary"]["global_coverage_mean"] <= 0.96
        assert out["summary"]["median_finite_width_mean"] > 0.0
        ratio = paired_median_width_ratio(out_dtaci, out)
        assert 0.5 <= ratio <= 2.5


def test_normalized_score_control_has_near_zero_infinite_intervals() -> None:
    out_norm = run_experiment(
        ExperimentConfig(
            data_name="garch_crisis",
            score_name="volatility_normalized",
            method_name="dtaci",
            T=2500,
            trials=2,
            alpha=0.1,
            seed=0,
            data_kwargs={"crisis_start": 1600, "crisis_end": 1850, "mult": 4.0},
            score_kwargs={"window": 600, "scale_window": 100},
            wandb_mode="disabled",
        )
    )
    assert out_norm["summary"]["inf_rate_mean"] < 0.03


def test_real_stock_fannie_mae_infinite_intervals_if_cached() -> None:
    if not (CACHE / "Fannie_Mae_garch.npz").exists():
        return
    base_kw = dict(
        data_name="stock_volatility",
        score_name="volatility_unnormalized",
        trials=1,
        alpha=0.1,
        seed=0,
        window=100,
        data_kwargs={"stock": "Fannie Mae"},
        score_kwargs={"window": 1250, "scale_window": 100},
        wandb_mode="disabled",
    )
    out_dtaci = run_experiment(ExperimentConfig(method_name="dtaci", **base_kw))
    out_pid = run_experiment(ExperimentConfig(method_name="dtaci_qt_pid", **base_kw))

    assert out_dtaci["summary"]["shift_inf_rate_mean"] > 0.10
    assert out_pid["summary"]["inf_rate_mean"] == 0.0
    assert out_pid["summary"]["shift_inf_rate_mean"] == 0.0
    assert 0.85 <= out_pid["summary"]["global_coverage_mean"] <= 0.95
