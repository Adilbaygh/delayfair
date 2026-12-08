"""English figures for the UMJ manuscript (paper/), built from results/*.csv.
Saved as both .pdf (for pdflatex) and .eps (journal preference)."""
import os
import sys

import logging
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.backends.backend_ps").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.bbox": "tight", "font.family": "serif",
                     "mathtext.fontset": "cm"})


def save(fig, name):
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)


def fig_lambda():
    cv = pd.read_csv(os.path.join(RES, "network_T_curves.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, k in zip(axes, ("dynamic", "kinematic")):
        c = cv[cv.delay == k]
        ax.plot(c["T"], c["Lambda0"], "k:", label=r"$\Lambda_0$")
        ax.plot(c["T"], c["Lambda_up"], "--", color="C3", label=r"$\Lambda_{\rm up}(T)$")
        ax.plot(c["T"], c["lambda*"], "-", color="C0", lw=1.8, label=r"$\lambda^*(T)$")
        ax.plot(c["T"], c["Lambda_low"], "-.", color="C2", label=r"$\Lambda_{\rm low}(T)$")
        ax.set_xscale("log")
        ax.set_ylim(0, 0.75)
        ax.set_xlabel(r"$T$, days")
        ax.set_title(f"{k} wave delays", fontsize=9)
        ax.axvline(10, color="gray", lw=0.6)
    axes[0].set_ylabel("guaranteed satisfaction")
    axes[0].legend(loc="lower right", fontsize=7)
    save(fig, "fig_lambda")


def fig_price():
    cv = pd.read_csv(os.path.join(RES, "network_T_curves.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    c = cv[cv.delay == "kinematic"]
    ax = axes[0]
    ax.loglog(c["T"], c["Delta"], "-", color="C0", lw=1.8, label=r"$\Delta(T)$")
    ax.loglog(c["T"], c["old_hi"], ":", color="C3", label=r"$\tau_{\max}\Lambda_0/T$")
    ax.loglog(c["T"], c["new_hi"], "--", color="C3", label=r"$\Lambda_0-\Lambda_{\rm low}(T)$")
    ax.loglog(c["T"], c["new_lo"], "--", color="C2", label=r"$\bar\kappa/T$")
    ax.loglog(c["T"], c["old_lo"], ":", color="C2", label=r"$\tau^\star\Lambda_0/T$")
    ax.set_xlabel(r"$T$, days")
    ax.set_ylabel("price of delay")
    ax.legend(fontsize=8.5)
    ax = axes[1]
    for k, col in (("dynamic", "C1"), ("kinematic", "C0")):
        c = cv[cv.delay == k]
        ax.semilogx(c["T"], c["T"] * c["Delta"], "-", color=col, lw=1.5, label=k)
        ax.axhline(c["kappa_bar"].iloc[0], color=col, ls=":", lw=0.8)
    ax.set_xlabel(r"$T$, days")
    ax.set_ylabel(r"$T\,\Delta(T)$, days")
    ax.legend(fontsize=7)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "fig_price")


def fig_gap():
    ver = pd.read_csv(os.path.join(RES, "verification_trials.csv"))
    h = pd.read_csv(os.path.join(RES, "gap_tightness_harmonic.csv"))
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ok = ver.lam < 1 - 1e-9
    ax.plot(ver.rho[ok], ver.gap_ratio[ok], ".", ms=3, alpha=0.6, label="random trees")
    ax.plot(h.rho, h["lambda*/Lambda_low"], "^", color="C3", ms=4, label="harmonic family")
    xmax = max(ver.rho.max(), h.rho.max())
    rc = os.path.join(RES, "review_checks.json")
    if os.path.exists(rc):
        import json
        with open(rc, encoding="utf-8") as fh:
            rows = json.load(fh)["R2_log_sharpness"]["rows"]
        g = pd.DataFrame(rows)
        g = g[g.R < 50]
        ax.plot(g.rho_code, g.ratio, "s", mfc="none", color="C2", ms=4,
                label="geometric family")
        xmax = max(xmax, g.rho_code.max())
    x = np.linspace(1, xmax, 10)
    ax.plot(x, x, "k--", lw=0.8, label=r"$y=\rho$")
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"$\lambda^*/\min\{1,\Lambda_{\rm low}\}$")
    ax.legend(fontsize=7)
    save(fig, "fig_gap")


def fig_volumes():
    v = pd.read_csv(os.path.join(RES, "network_fixed_volumes.csv"))
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for k, col in (("dynamic", "C1"), ("kinematic", "C0")):
        c = v[(v.delay == k) & v["T"].notna()]
        s = v[(v.delay == k) & v["T_full"].notna()].iloc[0]
        ax.plot(c["T"], c["lambda*"], color=col, label=fr"{k}, $T_{{\rm full}}={s.T_full:.2f}$")
        ax.axvline(s.T_full, color=col, ls=":", lw=0.8)
    ax.set_xlabel(r"$T$, days (fixed volumes $D_j$)")
    ax.set_ylabel(r"$\lambda^*(T)$")
    ax.legend(fontsize=7)
    save(fig, "fig_volumes")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_lambda()
    fig_price()
    fig_gap()
    fig_volumes()
    print("figures written to", OUT)
