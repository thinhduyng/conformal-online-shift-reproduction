
"""
Lab 2 Role B - Weakness 2 using C's harness.

Main experiment:
- stationary Gaussian data
- constant, MVP, AgACI, DtACI
- T = 2000, 6000, 20000
- multiple trials
- W&B logging through the harness
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aci_repro.harness import ExperimentConfig, run_experiment


ALPHA = 0.1

METHODS = ["constant", "mvp", "agaci", "dtaci"]
STREAM_LENGTHS = [2000, 6000, 20000]


def run_one(method, T, trials, seed, wandb_mode):
    """Run one experiment using the existing harness."""

    config = ExperimentConfig(
        data_name="stationary",
        score_name="gaussian_cdf",
        method_name=method,
        T=T,
        trials=trials,
        alpha=ALPHA,
        seed=seed,
        window=50,
        eval_windows=(20, 100, 500),

        data_kwargs={},
        score_kwargs={},
        method_kwargs={},

        wandb_project="aci-repro-lab2",
        wandb_entity=None,
        wandb_tags=("lab2", "weakness2", "stationary"),
        wandb_mode=wandb_mode,
        run_name=f"w2_{method}_T{T}",
        notes=(
            "Weakness 2: evaluate coverage gap of "
            f"{method} on stationary Gaussian data, T={T}"
        ),
    )

    result = run_experiment(config)

    if not isinstance(result, dict):
        raise TypeError(
            f"Expected run_experiment() to return dict, "
            f"got {type(result)}"
        )

    if "summary" not in result:
        raise KeyError(
            f"'summary' missing from result. "
            f"Available keys: {list(result.keys())}"
        )

    print(
        f"Finished: method={method}, T={T}, "
        f"trials={trials}"
    )

    print("  Summary keys:", list(result["summary"].keys()))
    print("  W&B URL:", result.get("wandb_url"))

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run Lab 2 Weakness 2 experiments."
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        help="Number of trials per experiment.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help="W&B logging mode.",
    )

    parser.add_argument(
        "--outdir",
        default="results/weakness2_harness",
        help="Directory for experiment outputs.",
    )

    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be at least 1.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Each item stores both the harness result and its metadata.
    records = []

    total_experiments = len(METHODS) * len(STREAM_LENGTHS)
    experiment_index = 0

    print("\n========================================")
    print("Lab 2 - Weakness 2")
    print("Stationary Gaussian experiment")
    print(f"Methods: {METHODS}")
    print(f"Stream lengths: {STREAM_LENGTHS}")
    print(f"Trials per experiment: {args.trials}")
    print(f"W&B mode: {args.wandb_mode}")
    print(f"Total experiments: {total_experiments}")
    print("========================================\n")

    # 4 methods x 3 stream lengths = 12 experiments.
    for T in STREAM_LENGTHS:
        for method in METHODS:
            experiment_index += 1

            print(
                f"\n[{experiment_index}/{total_experiments}] "
                f"Running {method}, T={T}..."
            )

            result = run_one(
                method=method,
                T=T,
                trials=args.trials,
                seed=args.seed,
                wandb_mode=args.wandb_mode,
            )

            # IMPORTANT:
            # method and T come from the loop, not from result.
            records.append({
                "method": method,
                "T": T,
                "trials": args.trials,
                "result": result,
            })

    # --------------------------------------------------
    # 1. Save summary.json
    # --------------------------------------------------

    serializable = []

    for record in records:
        result = record["result"]

        serializable.append({
            "method": record["method"],
            "T": record["T"],
            "trials": record["trials"],
            "summary": result["summary"],
            "wandb_url": result.get("wandb_url"),
        })

    json_path = outdir / "summary.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            serializable,
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print("\nSaved:", json_path)

    # --------------------------------------------------
    # 2. Extract metrics for CSV and plotting
    # --------------------------------------------------

    rows = []

    for record in records:
        result = record["result"]
        summary = result["summary"]

        rows.append({
            "method": record["method"],
            "T": record["T"],
            "trials": record["trials"],

            "mean_oracle_gap": summary.get(
                "mean_oracle_gap_mean"
            ),

            "mean_oracle_gap_std": summary.get(
                "mean_oracle_gap_std"
            ),

            "global_coverage": summary.get(
                "global_coverage_mean"
            ),

            "global_coverage_std": summary.get(
                "global_coverage_std"
            ),

            "local_coverage_mae": summary.get(
                "local_coverage_mae_mean"
            ),

            "wandb_url": result.get("wandb_url"),
        })

    # --------------------------------------------------
    # 3. Save summary.csv
    # --------------------------------------------------

    csv_path = outdir / "summary.csv"

    if rows:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

        print("Saved:", csv_path)

    # --------------------------------------------------
    # 4. Print concise experiment summary
    # --------------------------------------------------

    print("\n========== EXPERIMENT SUMMARY ==========")

    for row in rows:
        print(
            f"{row['method']:10s} "
            f"T={row['T']:6d} "
            f"oracle_gap={row['mean_oracle_gap']} "
            f"coverage={row['global_coverage']}"
        )

    print("========================================")

    # --------------------------------------------------
    # 5. Plot mean oracle coverage gap vs T
    # --------------------------------------------------

    valid_rows = [
        row for row in rows
        if row["mean_oracle_gap"] is not None
    ]

    if valid_rows:
        fig, ax = plt.subplots(figsize=(8, 5))

        for method in METHODS:
            method_rows = [
                row for row in valid_rows
                if row["method"] == method
            ]

            method_rows.sort(key=lambda row: row["T"])

            if not method_rows:
                continue

            ax.plot(
                [row["T"] for row in method_rows],
                [row["mean_oracle_gap"] for row in method_rows],
                marker="o",
                linewidth=2,
                label=method,
            )

        ax.set_xscale("log")
        ax.set_xlabel("Stream length T")
        ax.set_ylabel("Mean oracle coverage gap")
        ax.set_title(
            "Stationary data: coverage gap vs stream length"
        )

        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()

        plot_path = outdir / "coverage_gap.png"
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)

        print("\nSaved:", plot_path)

    else:
        print(
            "\nWARNING: No valid mean_oracle_gap_mean values "
            "were found. The plot was not generated."
        )

        print(
            "Check the summary metric names returned "
            "by the harness."
        )

    # --------------------------------------------------
    # 6. Finish
    # --------------------------------------------------

    print("\nAll experiments finished.")
    print("Results saved to:", outdir.resolve())

    if args.wandb_mode == "disabled":
        print(
            "W&B was disabled. No online runs were logged."
        )
    elif args.wandb_mode == "offline":
        print(
            "W&B runs were saved in offline mode. "
            "They have not necessarily been uploaded."
        )
    else:
        print(
            "Check the W&B project 'aci-repro-lab2' "
            "for the experiment runs."
        )


if __name__ == "__main__":
    main()
