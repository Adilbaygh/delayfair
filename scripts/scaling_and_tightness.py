"""(1) Computation time and LP size vs |J| (LP of Theorem 1 (i) vs Dinkelbach/min-cut).
(2) Tightness of the gap factor rho (harmonic example) and scatter lambda*/Lambda_low
    vs rho on the random verification trees.
"""
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from delayfair import bounds, dinkelbach_mincut, lambda_star, solve_lp  # noqa: E402
from delayfair.generators import harmonic_example, random_tree  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
SEED = 77


def scaling():
    rng = random.Random(SEED)
    rows = []
    for target_J in (10, 20, 30, 50, 75, 100):
        got = 0
        while got < 3:
            net = random_tree(int(2.2 * target_J), rng, head=True, tau_range=(0, 0.6))
            if abs(net.J - target_J) > max(2, 0.1 * target_J) or net.tau.max() >= 9.5:
                continue
            T = 10.0
            L0 = bounds(net, T)["Lambda0"]
            net = net.copy_with(D=net.D * L0 / 0.85)
            t0 = time.perf_counter(); lp = solve_lp(net, T); t_lp = time.perf_counter() - t0
            t0 = time.perf_counter(); dk = dinkelbach_mincut(net, T); t_dk = time.perf_counter() - t0
            rows.append({"target": target_J, "J": net.J, "E": net.E, "M": len(lp["ell"]),
                         "LP vars": int(lp["A"].sum()) + 1, "t_LP [s]": t_lp,
                         "t_mincut [s]": t_dk, "max-flows": dk["iters"],
                         "abs diff": abs(lp["lam"] - dk["lam"])})
            got += 1
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "scaling_trials.csv"), index=False)
    agg = df.groupby("target").agg({"J": "mean", "E": "mean", "LP vars": "mean",
                                  "t_LP [s]": "mean", "t_mincut [s]": "mean",
                                  "max-flows": "max", "abs diff": "max"}).reset_index(drop=True)
    agg.to_csv(os.path.join(RES, "scaling_summary.csv"), index=False)
    print(agg.to_string())
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.loglog(df.J, df["t_LP [s]"], "o", label="LP (HiGHS), Теорема 1 (i)")
    ax.loglog(df.J, df["t_mincut [s]"], "s", label="Динкельбах + min-cut, Теорема 1* (d)")
    ax.set_xlabel("|J|")
    ax.set_ylabel("вақт, с")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "fig6_scaling.png"))
    plt.close(fig)


def tightness():
    rows = []
    for n in range(2, 13):
        net = harmonic_example(n)
        T = float(n)
        b = bounds(net, T)
        lam = lambda_star(net, T)
        Hn = sum(1 / k for k in range(1, n + 1))
        rows.append({"n": n, "lambda*": lam, "Lambda_low": b["Lambda_low"],
                     "Lambda_up": b["Lambda_up"], "lambda*/Lambda_low": lam / b["Lambda_low"],
                     "rho": b["rho"], "H_n": Hn, "1+ln(n)": 1 + np.log(n)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "gap_tightness_harmonic.csv"), index=False)
    print(df.to_string())
    ver = pd.read_csv(os.path.join(RES, "verification_trials.csv"))
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ok = ver.lam < 1 - 1e-9
    ax.plot(ver.rho[ok], ver.gap_ratio[ok], ".", alpha=0.6, label="тасодифий дарахтлар")
    ax.plot(df.rho, df["lambda*/Lambda_low"], "r^", label="гармоник мисол (тенглик)")
    x = np.linspace(1, max(ver.rho.max(), df.rho.max()), 10)
    ax.plot(x, x, "k--", lw=1, label=r"$\lambda^*/\Lambda_{low}=\rho$")
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"$\lambda^*/\min\{1,\Lambda_{low}\}$")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "fig7_gap_rho.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    tightness()
    scaling()
