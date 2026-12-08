"""Theorem 2 (strengthened): closed-form two-sided bounds, the gap factor rho,
and the price of delay.

All quantities are in source units (chat, Dhat).  Users J(e) = column set B[e].
"""
from __future__ import annotations

import numpy as np

from .theorem1 import TOL, dinkelbach_mincut, kappa, rank_f


def per_edge_bounds(net, T):
    """low_e, up_e, rho_e for every edge (inf where chat_e = inf)."""
    th = net.theta(T)
    E = net.E
    low = np.full(E, np.inf)
    up = np.full(E, np.inf)
    rho = np.ones(E)
    for e in range(E):
        U = np.nonzero(net.B[e])[0]
        if not np.isfinite(net.chat[e]):
            continue
        low[e] = net.chat[e] / np.sum(net.Dhat[U] / th[U])
        # EDF (per-edge) value: min_k chat_e theta_k / Dhat({i in J(e): theta_i <= theta_k})
        vt = np.unique(th[U])
        P = np.array([net.Dhat[U][th[U] <= v + TOL].sum() for v in vt])
        up[e] = np.min(net.chat[e] * vt / P)
        # gap factor rho_e = 1 + sum_{k<M_e} (1 - vt_k / vt_{k+1})
        rho[e] = 1.0 + np.sum(1.0 - vt[:-1] / vt[1:])
    return low, up, rho


def bounds(net, T):
    """Dictionary of all closed-form quantities of Theorem 2 / 2*."""
    th = net.theta(T)
    low, up, rho = per_edge_bounds(net, T)
    DJ = net.B @ net.Dhat
    stat = np.where(np.isfinite(net.chat), net.chat * T / DJ, np.inf)
    L0 = float(stat.min())
    Estar = np.nonzero(np.abs(stat - L0) <= 1e-12 * max(1, L0))[0]
    tau_star = max(net.tau[net.B[e]].min() for e in Estar)
    tau_max, tau_min = float(net.tau.max()), float(net.tau.min())
    Llow, Lup = float(low.min()), float(up.min())
    rho_max = float(rho[np.isfinite(net.chat)].max())
    rho_log = 1.0 + np.log((T - tau_min) / (T - tau_max))
    return {
        "Lambda0": L0, "lambda0": min(1.0, L0), "Lambda_low": Llow, "Lambda_up": Lup,
        "low_e": low, "up_e": up, "rho_e": rho, "rho": rho_max, "rho_log": rho_log,
        "E_star": Estar, "tau_star": float(tau_star), "tau_max": tau_max,
        "tau_min": tau_min, "argmin_low": int(np.argmin(low)), "argmin_up": int(np.argmin(up)),
        "old_gap": T / (T - tau_max),
    }


def price_of_delay_bounds(b, T):
    """Corollary 1 of the article and its refinement (Lambda0 <= 1 assumed for the
    classical form)."""
    L0 = b["Lambda0"]
    lo_old = b["tau_star"] / T * L0
    hi_old = b["tau_max"] / T * L0
    hi_new = min(1, L0) - min(1, b["Lambda_low"])       # tighter closed-form upper bound
    lo_new = max(0.0, min(1, L0) - min(1, b["Lambda_up"]))
    return {"lo_old": lo_old, "hi_old": hi_old, "lo_new": lo_new, "hi_new": hi_new}


# ---------------------------------------------------------------- asymptotics
def kappa_bar(net, T_big=None):
    """Exact asymptotic constant of the price of delay for fixed demand RATES:
    Delta(T) = kappa_bar / T for all T >= T0 (Theorem 2*, part (c)).
    kappa_bar = max{ kappa(S)/dhat(S) : f(S)/dhat(S) = Lambda0 }.
    The maximiser is the bottleneck set of the min-cut at a large horizon."""
    dhat = net.Dhat  # interpret current Dhat as rates (per unit time)
    if T_big is None:
        T_big = 1e4 * max(1.0, net.tau.max())
    rate_net = net.copy_with(D=net.D * T_big)
    res = dinkelbach_mincut(rate_net, T_big)
    S = res["S"]
    kb = kappa(net, S) / dhat[S].sum()
    L0 = rank_f(net, S) / dhat[S].sum()
    return float(kb), S, float(L0)


def full_satisfaction_bracket(net):
    """For fixed VOLUMES Dhat: closed-form bracket of the minimal period T_full with
    lambda*(T) = 1:   max_{e,k} (tau_k + Dhat(A_e(k))/chat_e) <= T_full
                      <= tau_max + max_e Dhat(J(e))/chat_e ."""
    lo = 0.0
    for e in range(net.E):
        if not np.isfinite(net.chat[e]):
            continue
        U = np.nonzero(net.B[e])[0]
        for k in U:
            Ak = U[net.tau[U] >= net.tau[k] - TOL]
            lo = max(lo, net.tau[k] + net.Dhat[Ak].sum() / net.chat[e])
    DJ = net.B @ net.Dhat
    fin = np.isfinite(net.chat)
    hi = net.tau.max() + np.max(DJ[fin] / net.chat[fin])
    return float(lo), float(hi)
