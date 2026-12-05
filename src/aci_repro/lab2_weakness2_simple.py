"""Lab 2 Role B -- Weakness 2 (standalone, no harness changes needed).

DtACI pays a small "adaptivity tax" on stationary data: its coverage gap does not shrink
with T, while MVP / AgACI improve. Only imports the algorithms in conformal_methods.py.

Run (from the folder that contains aci_repro/, i.e. src/):
    python -m aci_repro.lab2_weakness2_simple --wandb-mode disabled   # quick local check
    python -m aci_repro.lab2_weakness2_simple --wandb-mode online     # log to W&B (tag lab2)
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from aci_repro.conformal_methods import GAMMAS, agaci, constant, dtaci, mvp

ALPHA = 0.1
METHODS = {
    "constant": lambda b, seed: constant(b, ALPHA),
    "mvp": lambda b, seed: mvp(b, ALPHA, seed=seed),
    "agaci": lambda b, seed: agaci(b, ALPHA),
    "dtaci": lambda b, seed: dtaci(b, ALPHA),
    "dtaci_g0": lambda b, seed: dtaci(b, ALPHA, gammas=[0.0] + list(GAMMAS)),  # + frozen expert
    "dtaci_g0_long": lambda b, seed: dtaci(b, ALPHA, gammas=[0.0] + list(GAMMAS), I=5000),
}
LAB = {"constant": "Constant α (control)", "mvp": "MVP", "agaci": "AgACI", "dtaci": "DtACI",
       "dtaci_g0": "DtACI + γ=0 expert", "dtaci_g0_long": "DtACI + γ=0 + long memory"}
COL = {"constant": "black", "mvp": "#2ca02c", "agaci": "#d62728", "dtaci": "#1f77b4",
       "dtaci_g0": "#ff7f0e", "dtaci_g0_long": "#9467bd"}


def make_data(kind: str, T: int, seed: int) -> np.ndarray:
    """Returns mu_t (mean of Y_t ~ N(mu_t, 1)) and draws y."""
    rng = np.random.default_rng(seed)
    if kind == "stationary":
        mu = np.zeros(T)
    elif kind == "jump":  # small oscillation, big oscillation in middle third
        t = np.arange(T)
        sign = np.where((t // 500) % 2 == 0, 1.0, -1.0)
        mu = sign * np.where((t >= T // 3) & (t < 2 * T // 3), 1.5, 0.075)
    else:
        raise ValueError(kind)
    return mu, rng.normal(mu, 1.0)


def oracle_gap(alphas: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """|true coverage of {y <= q(1-alpha_t)} - 0.9| under Y ~ N(mu, 1) (exact)."""
    a = np.clip(alphas, 1e-12, 1 - 1e-12)
    cov = norm.cdf(norm.ppf(1 - a) - mu)
    cov = np.where(alphas <= 0, 1.0, np.where(alphas >= 1, 0.0, cov))
    return np.abs(cov - (1 - ALPHA))


def run(kind: str, method: str, T: int, trials: int, seed: int) -> dict:
    seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(trials)]
    gaps = []
    for s in seeds:
        mu, y = make_data(kind, T, s)
        betas = (1.0 - norm.cdf(y)).tolist()  # beta_t = 1 - Phi(y_t)
        res = METHODS[method](betas, s)
        gaps.append(oracle_gap(np.asarray(res["alphas"]), mu))
    gaps = np.asarray(gaps)  # (trials, T)
    steady = gaps[:, T // 2:].mean(axis=1)
    return {
        "kind": kind, "method": method, "T": T,
        "steady": float(steady.mean()), "steady_se": float(steady.std(ddof=1) / np.sqrt(trials)),
        "mean": float(gaps.mean()), "phase3": float(gaps[:, 2 * T // 3:].mean()),
        "curve": gaps.mean(axis=0),
    }


def smooth(x, w=200):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--out", default="weakness2_figure.png")
    a = ap.parse_args()

    Ts = (2000, 6000, 20000)
    e1_methods = ["constant", "mvp", "agaci", "dtaci", "dtaci_g0"]
    e1 = {(T, m): run("stationary", m, T, a.trials, a.seed) for T in Ts for m in e1_methods}
    e2 = {m: run("jump", m, 6000, a.trials, a.seed) for m in ["dtaci", "dtaci_g0", "dtaci_g0_long"]}

    print("== Stationary: steady-state gap (2nd half) ==")
    for (T, m), r in e1.items():
        print(f"T={T:6d} {m:14s} {r['steady']:.4f} ± {r['steady_se']:.4f}")
    print("== Jump data, T=6000: mean gap / phase-3 gap ==")
    for m, r in e2.items():
        print(f"{m:14s} {r['mean']:.4f} / {r['phase3']:.4f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), dpi=200)
    for m in e1_methods:
        ax[0].errorbar(Ts, [e1[(T, m)]["steady"] for T in Ts],
                       yerr=[1.96 * e1[(T, m)]["steady_se"] for T in Ts], color=COL[m], marker="o",
                       capsize=3, ls="--" if m == "constant" else "-", label=LAB[m])
        c = smooth(e1[(Ts[-1], m)]["curve"])
        ax[1].plot(np.arange(len(c)) + 100, c, color=COL[m], ls="--" if m == "constant" else "-")
    ax[0].set_xscale("log"); ax[0].set_ylim(-0.0005, 0.0165)
    ax[0].set(xlabel="stream length T", ylabel="steady-state coverage gap",
              title="(a) Stationary data: DtACI gap barely shrinks")
    ax[0].legend(fontsize=7, loc="upper center", ncol=2); ax[0].grid(alpha=0.3)
    ax[1].set(xlabel="time t", ylabel="|true coverage − 0.9| (moving avg)", ylim=(0, 0.04),
              title=f"(b) Gap over time (T={Ts[-1]})"); ax[1].grid(alpha=0.3)
    ms = list(e2)
    ax[2].bar(range(3), [e2[m]["mean"] for m in ms], color=[COL[m] for m in ms])
    for i, m in enumerate(ms):
        ax[2].text(i, e2[m]["mean"] + 0.001, f"{e2[m]['mean']:.3f}", ha="center", fontsize=8)
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["DtACI", "+γ=0\n(free)", "+γ=0\n+long memory"], fontsize=8)
    ax[2].set(ylabel="mean coverage gap (jump data)", title="(c) Trade-off: longer memory hurts on jumps")
    ax[2].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(a.out); print("saved", a.out)

    if a.wandb_mode != "disabled":
        try:
            import wandb
        except ImportError:
            print("wandb not installed -> skipped logging"); return
        run_ = wandb.init(project="aci-repro-lab2", name="w2_summary", tags=["lab2", "weakness2"],
                          mode=a.wandb_mode, config={"trials": a.trials, "seed": a.seed, "alpha": ALPHA})
        tbl = wandb.Table(columns=["data", "T", "method", "steady_gap", "se", "mean_gap", "phase3_gap"])
        for r in list(e1.values()) + list(e2.values()):
            tbl.add_data(r["kind"], r["T"], r["method"], r["steady"], r["steady_se"], r["mean"], r["phase3"])
        run_.log({"results": tbl, "figure": wandb.Image(a.out)})
        print("W&B:", getattr(run_, "url", None)); run_.finish()


if __name__ == "__main__":
    main()
