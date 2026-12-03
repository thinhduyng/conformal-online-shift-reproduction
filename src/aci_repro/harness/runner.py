"""Clean simulation runner with fixed seeds and W&B logging (Lab 2 harness)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import inspect
from typing import Any

import numpy as np

from aci_repro.harness.data import DATA_REGISTRY
from aci_repro.harness.method import (
    METHOD_REGISTRY,
    ScoreMethod,
    get_method_kind,
    run_score_method,
)
from aci_repro.harness.metrics import evaluate_trial
from aci_repro.harness.score import SCORE_REGISTRY, ScoreResult


@dataclass
class ExperimentConfig:
    """Configuration for a single (data, score, method) simulation run."""

    data_name: str = "smooth"
    score_name: str = "gaussian_cdf"
    method_name: str = "dtaci"
    T: int = 6000
    trials: int = 20
    alpha: float = 0.1
    seed: int = 0
    window: int = 50
    eval_windows: tuple[int, ...] = (20, 100, 500)
    data_kwargs: dict[str, Any] = field(default_factory=dict)
    score_kwargs: dict[str, Any] = field(default_factory=dict)
    method_kwargs: dict[str, Any] = field(default_factory=dict)
    wandb_project: str = "aci-repro-lab2"
    wandb_entity: str | None = None
    wandb_tags: tuple[str, ...] = ("lab2",)
    wandb_mode: str = "online"  # "online" | "offline" | "disabled"
    run_name: str | None = None
    notes: str | None = None


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Pass only kwargs accepted by ``fn`` unless it accepts ``**kwargs``."""
    sig = inspect.signature(fn)
    params = sig.parameters.values()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return fn(*args, **kwargs)
    supported = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **supported)


def _is_batch_score_fn(fn: Any) -> bool:
    """Return True if ``fn`` is a batch score function taking ``scores`` as first arg."""
    if inspect.isclass(fn):
        return False
    params = list(inspect.signature(fn).parameters.values())
    return bool(params) and params[0].name == "scores"


def _run_method_for_trial(
    method_name: str,
    method_fn: Any,
    score_res: ScoreResult,
    alpha: float,
    seed: int,
    method_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch a level-space or score-space method and unify threshold outputs."""
    kind = get_method_kind(method_name)
    if kind == "level":
        kw = {"seed": seed, **method_kwargs}
        raw_res = _call_with_supported_kwargs(method_fn, score_res.betas, alpha, **kw)
        method_res = dict(raw_res)
        if (
            method_res.get("thresholds") is None
            and score_res.level_to_threshold is not None
            and method_res.get("alphas") is not None
        ):
            alphas_arr = np.asarray(method_res["alphas"], dtype=float)
            method_res["thresholds"] = score_res.level_to_threshold(alphas_arr).tolist()
        return method_res

    if score_res.raw_scores is None:
        raise ValueError(
            f"Score-space method '{method_name}' requires ScoreResult.raw_scores, "
            f"but score '{score_res.meta.get('score', 'unknown')}' returned None."
        )

    common_kw: dict[str, Any] = {
        "scale": score_res.scale,
        "q0": score_res.q0,
        "score_bound": score_res.score_bound,
        "seed": seed,
        **method_kwargs,
    }
    if _is_batch_score_fn(method_fn):
        raw_res = _call_with_supported_kwargs(
            method_fn, score_res.raw_scores, alpha, **common_kw
        )
        return dict(raw_res)

    factory_kw = {"alpha": alpha, **common_kw}
    obj = _call_with_supported_kwargs(method_fn, **factory_kw)
    if isinstance(obj, ScoreMethod):
        return run_score_method(obj, score_res.raw_scores)
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(
        f"Score method '{method_name}' must return a ScoreMethod (predict/update) "
        f"or result mapping, got {type(obj).__name__}."
    )


def _init_wandb(cfg: ExperimentConfig) -> Any | None:
    """Initialize a W&B run if enabled and available; return None otherwise."""
    if cfg.wandb_mode == "disabled":
        return None
    try:
        import wandb  # type: ignore[import-not-found]
    except ImportError:
        print("[harness] wandb not installed; skipping W&B logging.")
        return None

    name = cfg.run_name or f"{cfg.data_name}_{cfg.score_name}_{cfg.method_name}_s{cfg.seed}"
    return wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=name,
        tags=list(cfg.wandb_tags),
        notes=cfg.notes,
        mode=cfg.wandb_mode,
        config=asdict(cfg),
        reinit=True,
    )


def _safe_nanmean(stack: np.ndarray) -> np.ndarray:
    """Column-wise nanmean returning NaN (without warnings) on all-NaN columns."""
    valid = np.isfinite(stack)
    counts = np.sum(valid, axis=0)
    sums = np.sum(np.where(valid, stack, 0.0), axis=0)
    out = np.full(stack.shape[1], np.nan, dtype=float)
    nz = counts > 0
    out[nz] = sums[nz] / counts[nz]
    return out


def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    """Run ``cfg.trials`` independent trials with deterministic seeds and log to W&B."""
    if cfg.data_name not in DATA_REGISTRY:
        raise KeyError(f"Unknown data '{cfg.data_name}'. Available: {list(DATA_REGISTRY)}")
    if cfg.score_name not in SCORE_REGISTRY:
        raise KeyError(f"Unknown score '{cfg.score_name}'. Available: {list(SCORE_REGISTRY)}")
    if cfg.method_name not in METHOD_REGISTRY:
        raise KeyError(f"Unknown method '{cfg.method_name}'. Available: {list(METHOD_REGISTRY)}")

    data_fn = DATA_REGISTRY[cfg.data_name]
    score_fn = SCORE_REGISTRY[cfg.score_name]
    method_fn = METHOD_REGISTRY[cfg.method_name]

    trial_seeds = [int(s) for s in np.random.SeedSequence(cfg.seed).generate_state(cfg.trials)]
    sd = float(cfg.data_kwargs.get("sd", cfg.data_kwargs.get("noise_sd", 1.0)))

    trial_metrics: list[dict[str, Any]] = []
    for t_seed in trial_seeds:
        data_kw = {"T": cfg.T, "seed": t_seed, **cfg.data_kwargs}
        sim_data = _call_with_supported_kwargs(data_fn, **data_kw)

        score_kw = {"alpha": cfg.alpha, **cfg.score_kwargs}
        score_res = _call_with_supported_kwargs(score_fn, sim_data, **score_kw)

        method_res = _run_method_for_trial(
            method_name=cfg.method_name,
            method_fn=method_fn,
            score_res=score_res,
            alpha=cfg.alpha,
            seed=t_seed,
            method_kwargs=cfg.method_kwargs,
        )
        m = evaluate_trial(
            sim_data,
            method_res,
            alpha=cfg.alpha,
            window=cfg.window,
            sd=sd,
            eval_windows=cfg.eval_windows,
            burn_in=score_res.burn_in,
            raw_scores=score_res.raw_scores,
            score_bound=score_res.score_bound,
        )
        trial_metrics.append(m)

    # Dynamically aggregate every numeric scalar returned by evaluate_trial
    scalar_keys = sorted(
        {
            k
            for m in trial_metrics
            for k, v in m.items()
            if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
        }
    )
    summary: dict[str, float] = {}
    for k in scalar_keys:
        vals = [float(m[k]) for m in trial_metrics if k in m and np.isfinite(m[k])]
        if vals:
            summary[f"{k}_mean"] = float(np.mean(vals))
            summary[f"{k}_std"] = float(np.std(vals))

    # Mean curves across trials (aligned to evaluated length T_eval)
    T_eval = len(trial_metrics[0]["err"])
    mean_err = np.mean([m["err"] for m in trial_metrics], axis=0)
    mean_lc = _safe_nanmean(np.asarray([m["local_coverage"] for m in trial_metrics], dtype=float))
    curves: dict[str, Any] = {
        "mean_err": mean_err,
        "mean_local_coverage": mean_lc,
    }
    if "alphas" in trial_metrics[0]:
        curves["mean_alphas"] = np.mean([m["alphas"] for m in trial_metrics], axis=0)
    if "thresholds" in trial_metrics[0]:
        q_stack = np.asarray([m["thresholds"] for m in trial_metrics], dtype=float)
        curves["inf_rate"] = np.mean(~np.isfinite(q_stack), axis=0)
        q_fin = np.where(np.isfinite(q_stack), q_stack, np.nan)
        has_fin = np.any(np.isfinite(q_fin), axis=0)
        med_q = np.full(T_eval, np.nan, dtype=float)
        if np.any(has_fin):
            med_q[has_fin] = np.nanmedian(q_fin[:, has_fin], axis=0)
        curves["median_finite_thresholds"] = med_q
    if "coverage_gap" in trial_metrics[0]:
        curves["mean_oracle_gap"] = np.mean([m["coverage_gap"] for m in trial_metrics], axis=0)
    if "gamma_bar" in trial_metrics[0]:
        curves["mean_gamma_bar"] = np.mean([m["gamma_bar"] for m in trial_metrics], axis=0)

    wb_run = _init_wandb(cfg)
    wandb_url: str | None = None
    if wb_run is not None:
        wb_run.summary.update(summary)
        # Log subsampled trajectory (up to ~600 steps) to keep W&B payload light
        stride = max(1, T_eval // 600)
        for t in range(0, T_eval, stride):
            step_log: dict[str, float] = {
                "t": float(t),
                "mean_err": float(mean_err[t]),
            }
            if "mean_alphas" in curves and np.isfinite(curves["mean_alphas"][t]):
                step_log["mean_alpha"] = float(curves["mean_alphas"][t])
            if "median_finite_thresholds" in curves and np.isfinite(
                curves["median_finite_thresholds"][t]
            ):
                step_log["median_finite_threshold"] = float(
                    curves["median_finite_thresholds"][t]
                )
            if "inf_rate" in curves:
                step_log["inf_rate"] = float(curves["inf_rate"][t])
            if np.isfinite(mean_lc[t]):
                step_log["mean_local_coverage"] = float(mean_lc[t])
            if "mean_oracle_gap" in curves and np.isfinite(curves["mean_oracle_gap"][t]):
                step_log["mean_oracle_gap"] = float(curves["mean_oracle_gap"][t])
            if "mean_gamma_bar" in curves and np.isfinite(curves["mean_gamma_bar"][t]):
                step_log["mean_gamma_bar"] = float(curves["mean_gamma_bar"][t])
            wb_run.log(step_log, step=t)
        wandb_url = getattr(wb_run, "url", None)
        wb_run.finish()

    return {
        "config": cfg,
        "summary": summary,
        "curves": curves,
        "trials": trial_metrics,
        "wandb_url": wandb_url,
    }


def run_grid(
    data_names: list[str],
    method_names: list[str],
    score_name: str = "gaussian_cdf",
    **base_kwargs: Any,
) -> list[dict[str, Any]]:
    """Run a Cartesian grid over data regimes and methods."""
    results = []
    for d in data_names:
        for m in method_names:
            cfg = ExperimentConfig(
                data_name=d,
                score_name=score_name,
                method_name=m,
                **base_kwargs,
            )
            results.append(run_experiment(cfg))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Lab 2 simulation harness")
    ap.add_argument("--data", default="smooth", choices=list(DATA_REGISTRY))
    ap.add_argument("--score", default="gaussian_cdf", choices=list(SCORE_REGISTRY))
    ap.add_argument("--method", default="dtaci", choices=list(METHOD_REGISTRY))
    ap.add_argument("--T", type=int, default=6000)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=None, help="Fixed gamma for aci / fixed_aci")
    ap.add_argument("--wandb-project", default="aci-repro-lab2")
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    method_kwargs: dict[str, Any] = {}
    if args.gamma is not None:
        method_kwargs["gamma"] = args.gamma

    cfg = ExperimentConfig(
        data_name=args.data,
        score_name=args.score,
        method_name=args.method,
        T=args.T,
        trials=args.trials,
        alpha=args.alpha,
        seed=args.seed,
        method_kwargs=method_kwargs,
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
    )
    out = run_experiment(cfg)
    print(f"[{args.data} | {args.score} | {args.method}] Summary:")
    for k, v in sorted(out["summary"].items()):
        print(f"  {k}: {v:.5f}")
    if out["wandb_url"]:
        print(f"  W&B: {out['wandb_url']}")


if __name__ == "__main__":
    main()
