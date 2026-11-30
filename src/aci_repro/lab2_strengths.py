"""Lab 2 Role C: Strength experiments on simulated data using the modular harness.

Runs DtACI, AgACI, MVP, and fixed-gamma ACI across stationary, smooth, and jump
regimes with fixed seeds and W&B logging (tag: 'lab2').
"""

from __future__ import annotations

import argparse
from typing import Any

from aci_repro.harness import ExperimentConfig, run_experiment

STRENGTH_REGIMES = ["stationary", "smooth", "jump"]
STRENGTH_METHODS = ["dtaci", "agaci", "mvp", "fixed_aci"]


def run_strengths(
    T: int = 6000,
    trials: int = 50,
    alpha: float = 0.1,
    seed: int = 42,
    fixed_gamma: float = 0.05,
    wandb_project: str = "aci-repro-lab2",
    wandb_mode: str = "online",
) -> list[dict[str, Any]]:
    """Run all (regime x method) combinations for Role C's strength evidence."""
    outputs: list[dict[str, Any]] = []
    for regime in STRENGTH_REGIMES:
        for method in STRENGTH_METHODS:
            method_kwargs = {"gamma": fixed_gamma} if method == "fixed_aci" else {}
            cfg = ExperimentConfig(
                data_name=regime,
                score_name="gaussian_cdf",
                method_name=method,
                T=T,
                trials=trials,
                alpha=alpha,
                seed=seed,
                method_kwargs=method_kwargs,
                wandb_project=wandb_project,
                wandb_tags=("lab2", "strengths"),
                wandb_mode=wandb_mode,
                run_name=f"strength_{regime}_{method}",
            )
            out = run_experiment(cfg)
            s = out["summary"]
            print(
                f"{regime:10s} | {method:10s} | "
                f"global_cov={s.get('global_coverage_mean', float('nan')):.4f} | "
                f"oracle_gap={s.get('mean_oracle_gap_mean', float('nan')):.4f} | "
                f"local_mae={s.get('local_coverage_mae_mean', float('nan')):.4f}"
            )
            outputs.append(out)
    return outputs


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Lab 2 Role C strength experiments")
    ap.add_argument("--T", type=int, default=6000)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fixed-gamma", type=float, default=0.05)
    ap.add_argument("--wandb-project", default="aci-repro-lab2")
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    run_strengths(
        T=args.T,
        trials=args.trials,
        alpha=args.alpha,
        seed=args.seed,
        fixed_gamma=args.fixed_gamma,
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
