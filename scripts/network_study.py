"""Results on the network (section 7.4 of the article).

Until the real Gone Abat Jap hydraulic data (l_e, v_e, h_e, c_e, eta_e, D_j) are
available, a SYNTHETIC tree of the same size (36 nodes, 35 edges, 20 terminals) is
used: data/gaj_synthetic/{edges,users}.csv.  Put the real files into data/gaj/ and
run  python scripts/network_study.py data/gaj  to recompute everything.
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from delayfair import (Network, bounds, dinkelbach_mincut, full_satisfaction_bracket,  # noqa
                       kappa_bar, lambda_star, leximin, price_of_delay_bounds, simulate,
                       solve_lp)
from delayfair.generators import representative_gaj  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
MIN = 1.0 / 1440.0     # one minute in days
T_REF = 10.0           # decade

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": 0.3})


def load(data_dir, kind):
    return Network.from_csv(os.path.join(data_dir, "edges.csv"),
                            os.path.join(data_dir, "users.csv"),
                            delay_kind=kind, round_to=MIN, name=f"{os.path.basename(data_dir)}-{kind}")


def edge_name(net, e):
    return str(net.edge_nodes[e])


def main_table(net, T):
    t0 = time.perf_counter()
    lp = solve_lp(net, T)
    t_lp = time.perf_counter() - t0
    t0 = time.perf_counter()
    dk = dinkelbach_mincut(net, T)
    t_dk = time.perf_counter() - t0
    b = bounds(net, T)
    pod = price_of_delay_bounds(b, T)
    rnet = net.copy_with(D=net.D / T)          # demand rates
    kb, S_kb, _ = kappa_bar(rnet)
    lam = lp["lam"]
    nvar = int(lp["A"].sum())
    ncon = net.J + int(sum(((net.B[e][None, :] & lp["A"]).any(axis=1)).sum()
                           for e in range(net.E) if np.isfinite(net.chat[e])))
    row = {
        "network": net.name, "T [day]": T, "|E|": net.E, "|J|": net.J,
        "tau_min [day]": b["tau_min"], "tau_max [day]": b["tau_max"],
        "tau* [day]": b["tau_star"],
        "Lambda0": b["Lambda0"], "lambda*(T) LP": lam, "lambda*(T) min-cut": dk["lam"],
        "Lambda_low": b["Lambda_low"], "Lambda_up": b["Lambda_up"],
        "Delta(T)": min(1, b["Lambda0"]) - lam,
        "Cor1 lower (old) tau*L0/T": pod["lo_old"], "Cor1 upper (old) tau_max L0/T": pod["hi_old"],
        "lower (new) kappa_bar/T": kb / T if b["Lambda0"] <= 1 else np.nan,
        "upper (new) L0-Llow": pod["hi_new"],
        "kappa_bar [day]": kb, "rho": b["rho"], "1+ln(...)": b["rho_log"],
        "T/(T-tau_max)": b["old_gap"], "lambda*/Lambda_low": lam / min(1, b["Lambda_low"]),
        "E* (static bottleneck)": ",".join(edge_name(net, e) for e in b["E_star"]),
        "argmin Lambda_low": edge_name(net, b["argmin_low"]),
        "argmin Lambda_up": edge_name(net, b["argmin_up"]),
        "|S*|": int(dk["S"].sum()), "Dinkelbach max-flows": dk["iters"],
        "LP vars": nvar + 1, "LP constraints": ncon,
        "t_LP [ms]": 1e3 * t_lp, "t_mincut [ms]": 1e3 * t_dk,
    }
    return row, lp, dk


def main(data_dir=None):
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    if data_dir is None:
        data_dir = os.path.join(ROOT, "data", "gaj_representative")
        if not os.path.exists(os.path.join(data_dir, "edges.csv")):
            representative_gaj(data_dir)
    nets = {k: load(data_dir, k) for k in ("dynamic", "kinematic")}
    for n in nets.values():
        print(n.summary())

    # ---------------- Table: main results at T = 10 days, both delay formulas
    rows, keep = [], {}
    for k, net in nets.items():
        row, lp, dk = main_table(net, T_REF)
        rows.append(row)
        keep[k] = (lp, dk)
    tab = pd.DataFrame(rows).T
    tab.columns = list(nets.keys())
    tab.to_csv(os.path.join(RES, "network_T10.csv"))
    print(tab.to_string())

    net = nets["kinematic"]          # the conservative (longer) delays are the main case
    lp, dk = keep["kinematic"]

    # ---------------- Table: per user
    lev, rounds = leximin(net, T_REF)
    sim = simulate(net, T_REF, lp, MIN)
    users = pd.DataFrame({
        "user": net.users, "tau_j [day]": net.tau, "H_j": net.H, "D_j [m3]": net.D,
        "in S* (bottleneck)": dk["S"], "lambda* share (LP plan)": sim["sat"],
        "leximin level": lev,
        "tail-end rank (by tau)": pd.Series(net.tau).rank(ascending=False).astype(int).values,
    }).sort_values("tau_j [day]", ascending=False)
    users.to_csv(os.path.join(RES, "network_users_T10.csv"), index=False)
    sim_info = {"max inflow / capacity": sim["max_cap_ratio"],
                "min delivered/D": float(sim["sat"].min()), "lambda*": lp["lam"],
                "leximin rounds": [(float(t), [net.users[j] for j in u]) for t, u in rounds]}
    with open(os.path.join(RES, "network_simulation_T10.json"), "w", encoding="utf-8") as fh:
        json.dump(sim_info, fh, indent=2, ensure_ascii=False)
    print(json.dumps(sim_info, indent=1, ensure_ascii=False)[:800])

    # ---------------- T-dependence with fixed demand rates d = D / 10
    curves = []
    for k, nk in nets.items():
        d = nk.D / T_REF
        tmax = nk.tau.max()
        Ts = np.unique(np.concatenate([tmax * np.geomspace(1.02, 30 / tmax, 70), [T_REF]]))
        Ts = Ts[Ts <= 30]
        rnet = nk.copy_with(D=d)
        kb, _, _ = kappa_bar(rnet)
        for T in Ts:
            nT = nk.copy_with(D=d * T)
            b = bounds(nT, T)
            lam = lambda_star(nT, T)
            lam_mc = dinkelbach_mincut(nT, T)["lam"]      # independent cross-check
            curves.append({"delay": k, "T": T, "lambda*": lam, "lambda* min-cut": lam_mc, "Lambda_low": b["Lambda_low"],
                           "Lambda_up": b["Lambda_up"], "Lambda0": b["Lambda0"],
                           "Delta": min(1, b["Lambda0"]) - lam,
                           "old_lo": b["tau_star"] / T * b["Lambda0"],
                           "old_hi": b["tau_max"] / T * b["Lambda0"],
                           "new_lo": kb / T, "new_hi": b["Lambda0"] - min(1, b["Lambda_low"]),
                           "kappa_bar": kb})
    cv = pd.DataFrame(curves)
    cv.to_csv(os.path.join(RES, "network_T_curves.csv"), index=False)
    print("max |LP - min-cut| along the T-curves:", float((cv["lambda*"] - cv["lambda* min-cut"]).abs().max()))
    for k in nets:
        c = cv[cv.delay == k]
        TD = (c["T"] * c["Delta"]).values
        print(k, "T*Delta nonincreasing:", bool(np.all(np.diff(TD) <= 1e-9 * (1 + TD[:-1]))))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, k in zip(axes, nets):
        c = cv[cv.delay == k]
        ax.plot(c["T"], c["Lambda0"], "k:", label=r"$\Lambda_0$ (static)")
        ax.plot(c["T"], c["Lambda_up"], "C3--", label=r"$\Lambda_{up}(T)$")
        ax.plot(c["T"], c["lambda*"], "C0-", lw=2, label=r"$\lambda^*(T)$ (LP)")
        ax.plot(c["T"], c["Lambda_low"], "C2-.", label=r"$\Lambda_{low}(T)$")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("T, кун")
        ax.set_title(f"{'динамик' if k == 'dynamic' else 'кинематик'} кечикиш")
        ax.axvline(T_REF, color="gray", lw=0.7)
    axes[0].set_ylabel("кафолат даражаси")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.savefig(os.path.join(FIG, "fig1_lambda_vs_T.png"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    c = cv[cv.delay == "kinematic"]
    ax = axes[0]
    ax.loglog(c["T"], c["Delta"], "C0-", lw=2, label=r"$\Delta(T)$ (аниқ)")
    ax.loglog(c["T"], c["old_hi"], "C3:", label=r"$\tau_{\max}\Lambda_0/T$ (эски юқори)")
    ax.loglog(c["T"], c["new_hi"], "C3--", label=r"$\Lambda_0-\Lambda_{low}$ (янги юқори)")
    ax.loglog(c["T"], c["new_lo"], "C2--", label=r"$\bar\kappa/T$ (янги қуйи)")
    ax.loglog(c["T"], c["old_lo"], "C2:", label=r"$\tau^\star\Lambda_0/T$ (эски қуйи)")
    ax.set_xlabel("T, кун")
    ax.set_ylabel("кечикиш нархи")
    ax.legend(fontsize=7)
    ax.set_title("кинематик кечикиш")
    ax = axes[1]
    for k, st in (("dynamic", "C1-"), ("kinematic", "C0-")):
        c = cv[cv.delay == k]
        ax.semilogx(c["T"], c["T"] * c["Delta"], st, lw=2,
                    label=f"$T\\Delta(T)$, {'динамик' if k == 'dynamic' else 'кинематик'}")
        ax.axhline(c["kappa_bar"].iloc[0], color=st[:2], ls=":", lw=1)
    ax.set_xlabel("T, кун")
    ax.set_ylabel(r"$T\,\Delta(T)$, кун")
    ax.set_title(r"$T\Delta(T)\downarrow\bar\kappa$ (Теорема 2*, (c))")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "fig2_price_of_delay.png"))
    plt.close(fig)

    # ---------------- fixed VOLUMES: concavity in T and minimal period T_full
    vol = []
    for k, nk in nets.items():
        lo, hi = full_satisfaction_bracket(nk)
        tmax = nk.tau.max()
        Ts = np.linspace(tmax * 1.02, hi * 1.15, 80)
        lam = [lambda_star(nk, T) for T in Ts]
        a, bb = tmax, hi
        for _ in range(60):
            mid = 0.5 * (a + bb)
            if lambda_star(nk, mid) >= 1 - 1e-10:
                bb = mid
            else:
                a = mid
        vol.append({"delay": k, "T_full": bb, "bracket_lo": lo, "bracket_hi": hi,
                    "T_full_no_delay": float(np.max((nk.B @ nk.Dhat) / nk.chat))})
        for T, l in zip(Ts, lam):
            vol.append({"delay": k, "T": T, "lambda*": l})
    vdf = pd.DataFrame(vol)
    vdf.to_csv(os.path.join(RES, "network_fixed_volumes.csv"), index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for k, col in (("dynamic", "C1"), ("kinematic", "C0")):
        c = vdf[(vdf.delay == k) & vdf["T"].notna()]
        s = vdf[(vdf.delay == k) & vdf["T_full"].notna()].iloc[0]
        ax.plot(c["T"], c["lambda*"], color=col,
                label=f"{'динамик' if k == 'dynamic' else 'кинематик'}: $T_{{full}}$={s.T_full:.3f}")
        ax.axvline(s.T_full, color=col, ls=":", lw=1)
    ax.set_xlabel("T, кун (ҳажмлар $D_j$ ўзгармас)")
    ax.set_ylabel(r"$\lambda^*(T)$")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "fig3_fixed_volumes.png"))
    plt.close(fig)
    print(vdf[vdf["T_full"].notna()].dropna(axis=1).to_string())

    # ---------------- per-user picture
    fig, ax = plt.subplots(figsize=(8, 3.6))
    u = users.reset_index(drop=True)
    colors = ["C3" if s else "C0" for s in u["in S* (bottleneck)"]]
    ax.bar(range(len(u)), u["leximin level"], color=colors)
    ax.axhline(lp["lam"], color="k", ls="--", lw=1, label=r"$\lambda^*(10)$")
    ax.set_xticks(range(len(u)))
    ax.set_xticklabels([f"{a}\n{t*24:.1f}h" for a, t in zip(u["user"], u["tau_j [day]"])],
                       fontsize=6)
    ax.set_ylabel("лексимин қондирилиш")
    ax.set_title("Фойдаланувчилар (кечикиш камайиш тартибида); қизил: тор жой тўплами $S^*$")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "fig4_users_leximin.png"))
    plt.close(fig)

    # ---------------- physical simulation picture (head edge + one tail-end user)
    _sim_figure(net, lp)
    return tab


def _sim_figure(net, lp):
    dt = MIN
    T = T_REF
    K = int(round(T / dt)) + 1
    bounds_, rates = lp["bounds"], lp["rates"]
    t = (np.arange(K) + 0.5) * dt
    head = net.root_edges[0]
    m = np.searchsorted(bounds_, t, side="left") - 1
    ok = (m >= 0) & (m < len(bounds_) - 1)
    inflow = np.zeros(K)
    inflow[ok] = rates[:, m[ok]].sum(axis=0)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(t, inflow / 86400, label="бош қирра кириш сарфи")
    ax.axhline(net.c[head] / 86400, color="k", ls="--", lw=1, label="$c_{e_0}$")
    ax.set_xlabel("t, кун")
    ax.set_ylabel("м³/с")
    ax.set_title("LP жадвали (Теорема 1 (iii)), манба вақти")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "fig5_head_inflow.png"))
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
