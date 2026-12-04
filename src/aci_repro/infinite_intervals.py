"""Infinite intervals in volatility crises & Conformal PID score-space fixes.

Demonstrates how level-space DtACI outputs infinite prediction intervals (-inf, inf)
during volatility crises while maintaining healthy coverage plots, and evaluates
score-space quantile-tracking fixes:
  1. Simulated GARCH(1,1) crisis (unnormalized main + normalized control) comparing
     level-space DtACI against score-space fixes (``dtaci_qt``, ``quantile_tracking``,
     ``dtaci_qt_pid``) on miscoverage, crisis infinite-interval rate, empty-set rate,
     median finite width, and paired median width ratio.
  2. Real stock volatility validation on cached GARCH(1,1) forecasts (Fannie Mae,
     AMD, Nvidia, BlackBerry) when cache files are available.
"""

from __future__ import annotations

import argparse
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from aci_repro.harness import ExperimentConfig, run_experiment
from aci_repro.paths import CACHE
from aci_repro.plotting import METHOD_COLORS, savefig, use_style

METHODS = ["dtaci", "dtaci_qt", "quantile_tracking", "dtaci_qt_pid"]
METHOD_LABELS = {
    "dtaci": "DtACI (paper)",
    "dtaci_qt": "DtACI-QT (fix)",
    "quantile_tracking": "Quantile Tracking (P)",
    "dtaci_qt_pid": "DtACI-QT + Sat. Integrator",
    "agaci": "AgACI",
    "mvp": "MVP",
}
REAL_STOCKS = ["Fannie Mae", "AMD", "Nvidia", "BlackBerry"]


def paired_median_width_ratio(
    ref_out: dict[str, Any],
    cand_out: dict[str, Any],
) -> float:
    """Compute trial-averaged median(q_cand / q_ref) over jointly finite positive steps."""
    ratios: list[float] = []
    for ref_t, cand_t in zip(ref_out["trials"], cand_out["trials"]):
        q_ref = np.asarray(ref_t["thresholds"], dtype=float)
        q_cand = np.asarray(cand_t["thresholds"], dtype=float)
        valid = np.isfinite(q_ref) & np.isfinite(q_cand) & (q_ref > 0.0) & (q_cand >= 0.0)
        if np.any(valid):
            ratios.append(float(np.median(q_cand[valid] / q_ref[valid])))
    return float(np.mean(ratios)) if ratios else float("nan")


def _print_table(title: str, results: dict[str, dict[str, Any]], ref_name: str = "dtaci") -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Method':<26} | {'Miscov':>7} | {'CrisisErr':>9} | "
        f"{'InfRate':>7} | {'CrisisInf':>9} | {'Empty':>6} | {'MedW':>10} | {'W/DtACI':>7}"
    )
    print(header)
    print("-" * len(header))
    ref_out = results.get(ref_name)
    for name, out in results.items():
        s = out["summary"]
        ratio = (
            1.0
            if name == ref_name
            else (paired_median_width_ratio(ref_out, out) if ref_out is not None else float("nan"))
        )
        print(
            f"{METHOD_LABELS.get(name, name):<26} | "
            f"{s.get('global_miscoverage_mean', float('nan')):>7.3f} | "
            f"{s.get('shift_miscoverage_mean', float('nan')):>9.3f} | "
            f"{s.get('inf_rate_mean', float('nan')):>6.1%}  | "
            f"{s.get('shift_inf_rate_mean', float('nan')):>8.1%}  | "
            f"{s.get('empty_rate_mean', float('nan')):>5.1%} | "
            f"{s.get('median_finite_width_mean', float('nan')):>10.2e} | "
            f"{ratio:>7.2f}"
        )


def plot_trajectory(
    results: dict[str, dict[str, Any]],
    shift_window: tuple[int, int] | None,
    title: str,
    fig_name: str,
    x_axis: np.ndarray | None = None,
    x_label: str = "day",
    alpha: float = 0.1,
) -> None:
    """Plot half-widths (log scale with infinite-interval ticks) and 100-day local coverage."""
    use_style()
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True)

    dtaci_trial = results["dtaci"]["trials"][0]
    q_dtaci = np.asarray(dtaci_trial["thresholds"], dtype=float)
    n_eval = len(q_dtaci)
    x = np.arange(n_eval) if x_axis is None else x_axis[:n_eval]

    fin_dtaci = np.isfinite(q_dtaci)
    plot_methods = [m for m in ("dtaci", "dtaci_qt", "dtaci_qt_pid") if m in results]

    finite_vals = [q_dtaci[fin_dtaci & (q_dtaci > 0)]]
    for m in plot_methods:
        q = np.asarray(results[m]["trials"][0]["thresholds"], dtype=float)
        pos_fin = np.isfinite(q) & (q > 0.0)
        if m != "dtaci":
            finite_vals.append(q[pos_fin])
        axes[0].semilogy(
            x,
            np.where(pos_fin, q, np.nan),
            lw=1.1,
            color=METHOD_COLORS.get(m),
            label=f"{METHOD_LABELS.get(m, m)}: half-width",
        )

    all_pos = np.concatenate([v for v in finite_vals if len(v) > 0])
    ymin = float(np.percentile(all_pos, 0.5)) * 0.3 if len(all_pos) > 0 else 1e-6
    ymax = float(np.max(all_pos)) * 3.0 if len(all_pos) > 0 else 1.0
    inf_idx = np.where(~fin_dtaci)[0]
    if len(inf_idx) > 0:
        axes[0].plot(
            x[inf_idx],
            np.full(len(inf_idx), ymax),
            "|",
            color="#d62728",
            ms=10,
            mew=1.2,
            label=f"DtACI interval = (-inf, inf) ({np.mean(~fin_dtaci):.1%} all days)",
        )
    axes[0].set_ylim(ymin, ymax * 2.5)
    axes[0].set_ylabel("interval half-width (log)")
    axes[0].set_title(title)
    axes[0].legend(fontsize=8.5, loc="lower right")

    for m in plot_methods:
        trial = results[m]["trials"][0]
        lc = np.asarray(trial["local_coverage"], dtype=float)
        cov = float(trial["global_coverage"])
        axes[1].plot(
            x,
            lc,
            lw=1.1,
            color=METHOD_COLORS.get(m),
            label=f"{METHOD_LABELS.get(m, m)}: overall cov {cov:.3f}",
        )
    axes[1].axhline(1.0 - alpha, color=METHOD_COLORS["target"], ls="--", lw=1.0)
    axes[1].set_ylabel("local coverage (100 d)")
    axes[1].set_xlabel(x_label)
    axes[1].legend(fontsize=8.5, loc="lower right")

    if shift_window is not None:
        s0, s1 = shift_window
        s0 = max(0, min(s0, n_eval - 1))
        s1 = max(s0, min(s1, n_eval - 1))
        for ax in axes:
            ax.axvspan(x[s0], x[s1], color="#d62728", alpha=0.09)

    fig.tight_layout()
    savefig(fig, fig_name)
    plt.close(fig)


def run_simulated(
    T: int = 5000,
    trials: int = 10,
    alpha: float = 0.1,
    seed: int = 0,
    cal_window: int = 1250,
    scale_window: int = 100,
    crisis: tuple[int, int] = (2500, 2800),
    mult: float = 4.0,
    methods: list[str] | None = None,
    wandb_project: str = "aci-repro-lab2",
    wandb_mode: str = "disabled",
    save_plots: bool = True,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run simulated GARCH crisis (unnormalized main + normalized control)."""
    method_list = list(METHODS if methods is None else methods)
    data_kwargs = {
        "crisis_start": crisis[0],
        "crisis_end": crisis[1],
        "mult": mult,
    }
    score_kwargs = {"window": cal_window, "scale_window": scale_window}

    unnorm_results: dict[str, dict[str, Any]] = {}
    for m in method_list:
        cfg = ExperimentConfig(
            data_name="garch_crisis",
            score_name="volatility_unnormalized",
            method_name=m,
            T=T,
            trials=trials,
            alpha=alpha,
            seed=seed,
            window=100,
            eval_windows=(20, 100, 500),
            data_kwargs=data_kwargs,
            score_kwargs=score_kwargs,
            wandb_project=wandb_project,
            wandb_tags=("lab2", "infinite-intervals", "simulated", "unnormalized"),
            wandb_mode=wandb_mode,
            run_name=f"infinite_intervals_garch_unnorm_{m}",
        )
        unnorm_results[m] = run_experiment(cfg)

    norm_results: dict[str, dict[str, Any]] = {}
    for m in ("dtaci", "dtaci_qt"):
        if m not in method_list:
            continue
        cfg = ExperimentConfig(
            data_name="garch_crisis",
            score_name="volatility_normalized",
            method_name=m,
            T=T,
            trials=trials,
            alpha=alpha,
            seed=seed,
            window=100,
            eval_windows=(20, 100, 500),
            data_kwargs=data_kwargs,
            score_kwargs=score_kwargs,
            wandb_project=wandb_project,
            wandb_tags=("lab2", "infinite-intervals", "simulated", "normalized-control"),
            wandb_mode=wandb_mode,
            run_name=f"infinite_intervals_garch_norm_{m}",
        )
        norm_results[m] = run_experiment(cfg)

    _print_table(
        f"Infinite Intervals (Simulated GARCH Crisis, Unnormalized — {trials} trials, mult={mult}x)",
        unnorm_results,
    )
    _print_table(
        f"Infinite Intervals (Simulated GARCH Crisis, Normalized Control — {trials} trials)",
        norm_results,
    )

    if save_plots and "dtaci" in unnorm_results:
        shift_eval = (crisis[0] - cal_window, crisis[1] - cal_window)
        plot_trajectory(
            unnorm_results,
            shift_window=shift_eval,
            title="Infinite Intervals (Simulated GARCH Crisis, Unnormalized): DtACI vs Quantile Tracking",
            fig_name="infinite_intervals_garch_crisis",
            x_label="evaluation day",
            alpha=alpha,
        )

    return {"unnormalized": unnorm_results, "normalized": norm_results}


def run_real_stocks(
    stocks: list[str] | None = None,
    alpha: float = 0.1,
    cal_window: int = 1250,
    scale_window: int = 100,
    methods: list[str] | None = None,
    wandb_project: str = "aci-repro-lab2",
    wandb_mode: str = "disabled",
    save_plots: bool = True,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Validate infinite-interval behavior on cached real stock GARCH(1,1) forecasts."""
    stock_list = list(REAL_STOCKS if stocks is None else stocks)
    method_list = list(METHODS if methods is None else methods)
    all_outputs: dict[str, dict[str, dict[str, Any]]] = {}

    for stock in stock_list:
        cache_file = CACHE / f"{stock.replace(' ', '_')}_garch.npz"
        if not cache_file.exists():
            print(f"[infinite_intervals] Skipping {stock}: cache file not found at {cache_file}")
            continue

        stock_results: dict[str, dict[str, Any]] = {}
        for m in method_list:
            cfg = ExperimentConfig(
                data_name="stock_volatility",
                score_name="volatility_unnormalized",
                method_name=m,
                trials=1,
                alpha=alpha,
                seed=0,
                window=100,
                eval_windows=(20, 100, 500),
                data_kwargs={"stock": stock},
                score_kwargs={"window": cal_window, "scale_window": scale_window},
                wandb_project=wandb_project,
                wandb_tags=("lab2", "infinite-intervals", "real-stocks", stock.lower().replace(" ", "_")),
                wandb_mode=wandb_mode,
                run_name=f"infinite_intervals_stock_{stock.lower().replace(' ', '_')}_{m}",
            )
            stock_results[m] = run_experiment(cfg)

        _print_table(
            f"Infinite Intervals (Real Stock: {stock}, Unnormalized — 2008 Crisis Highlighted)",
            stock_results,
        )
        all_outputs[stock] = stock_results

        if save_plots and stock == "Fannie Mae" and "dtaci" in stock_results:
            from aci_repro.harness.data import generate_stock_volatility

            sd = generate_stock_volatility(stock=stock)
            dates = sd.meta["dates"][cal_window:]
            sw = sd.meta.get("shift_window")
            shift_eval = (sw[0] - cal_window, sw[1] - cal_window) if sw is not None else None
            plot_trajectory(
                stock_results,
                shift_window=shift_eval,
                title="Infinite Intervals (Real Stock: Fannie Mae, Unnormalized): 2008 Crisis vs QT Fix",
                fig_name="infinite_intervals_fannie_mae",
                x_axis=dates,
                x_label="date",
                alpha=alpha,
            )

    return all_outputs


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run infinite-intervals experiments (simulated GARCH crisis & real stocks)"
    )
    ap.add_argument("--T", type=int, default=5000)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-baselines", action="store_true", help="Also include agaci and mvp")
    ap.add_argument("--skip-stocks", action="store_true", help="Skip cached real stock runs")
    ap.add_argument("--no-plots", action="store_true", help="Skip saving figures")
    ap.add_argument("--wandb-project", default="aci-repro-lab2")
    ap.add_argument("--wandb-mode", default="disabled", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    methods = list(METHODS)
    if args.all_baselines:
        methods.extend(["agaci", "mvp"])

    run_simulated(
        T=args.T,
        trials=args.trials,
        alpha=args.alpha,
        seed=args.seed,
        methods=methods,
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
        save_plots=not args.no_plots,
    )
    if not args.skip_stocks:
        run_real_stocks(
            alpha=args.alpha,
            methods=methods,
            wandb_project=args.wandb_project,
            wandb_mode=args.wandb_mode,
            save_plots=not args.no_plots,
        )


if __name__ == "__main__":
    main()
