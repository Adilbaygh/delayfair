"""Theorem 2 (strengthened): closed-form two-sided bounds, the gap factor rho,
and the price of delay.

All quantities are in source units (chat, Dhat).  Users J(e) = column set B[e].
"""
from __future__ import annotations

from fractions import Fraction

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
        P = np.array([net.Dhat[U][th[U] <= v].sum() for v in vt])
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
    Estar = static_tight_edges(net)[1]          # exact ties (T cancels)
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
# Lemma 3 and Theorem 2(iii) are statements about exact equalities f(S) = Lambda0 dhat(S)
# and exact signs.  A relative tolerance can merge an edge whose static ratio exceeds
# Lambda0 by 1e-14 and change kappa_bar by O(1) and T0 from ~5e13 to 0 (third
# independent review).  Therefore all ties and signs below are decided in exact rational
# arithmetic for the floating-point data (every float is a rational number); infinite
# capacities are kept as an exact symbol (None).

def _F(x):
    return Fraction(float(x))


def _dhat_exact(net, S):
    return sum((_F(d) for d in net.Dhat[np.asarray(S, dtype=bool)]), Fraction(0))


def _f_exact(net, R):
    """Static laminar rank f(R) in exact rational arithmetic; None if infinite."""
    R = np.asarray(R, dtype=bool)
    term_user = {e: j for j, e in enumerate(net.user_edge)}
    cap = [None if not np.isfinite(c) else _F(c) for c in net.chat]
    fe = [Fraction(0)] * net.E
    for e in net.post_order:
        if net.terminal[e]:
            v = cap[e] if R[term_user[e]] else Fraction(0)
        else:
            ch = [fe[c] for c in net.children_edges[e]]
            v = None if any(x is None for x in ch) else sum(ch, Fraction(0))
            if cap[e] is not None and (v is None or cap[e] < v):
                v = cap[e]
        fe[e] = v
    top = [fe[e] for e in net.root_edges]
    return None if any(x is None for x in top) else sum(top, Fraction(0))


def _kappa_exact(net, S):
    """kappa(S) = int_0^inf [f(S) - f(S cap {tau_j <= u})] du in exact arithmetic
    (None if f(S) is infinite)."""
    S = np.asarray(S, dtype=bool)
    fS = _f_exact(net, S)
    if fS is None:
        return None
    u = sorted(set([0.0] + [float(t) for t in net.tau]))
    out = Fraction(0)
    for k in range(len(u) - 1):
        sub = S & (net.tau <= u[k])
        fs = _f_exact(net, sub)
        out += (_F(u[k + 1]) - _F(u[k])) * (fS - fs)
    return out


def _static_exact(net):
    """Exact Lambda0 (Fraction) and the exact set E* of finite edges attaining it."""
    ratios = {}
    for e in range(net.E):
        if np.isfinite(net.chat[e]):
            ratios[e] = _F(net.chat[e]) / _dhat_exact(net, net.B[e])
    L0 = min(ratios.values())
    Estar = np.array(sorted(e for e, r in ratios.items() if r == L0), dtype=int)
    return L0, Estar


def static_tight_edges(net, rtol=None):
    """Lambda0 = min_e chat_e / dhat(J(e)) (uncapped, net.Dhat read as RATES) and the
    set E* of finite-capacity edges attaining it.  Ties are decided exactly in rational
    arithmetic for the floating-point data (default).  A float rtol may be passed only
    for comparison with the old tolerance-based behaviour."""
    DJ = net.B @ net.Dhat
    if rtol is None:
        L0, Estar = _static_exact(net)
        return float(L0), Estar, DJ
    fin = np.isfinite(net.chat)
    stat = np.where(fin, net.chat / DJ, np.inf)
    L0 = float(stat.min())
    Estar = np.nonzero(fin & (stat <= L0 * (1 + rtol)))[0]
    return L0, Estar, DJ


def kappa_bar(net, rtol=None, exact=False):
    """Exact asymptotic constant of the price of delay for fixed demand RATES
    (net.Dhat is read as rates):  Delta(T) = kappa_bar / T for all T >= T0, where
        kappa_bar = max{ kappa(S)/dhat(S) : f(S) = Lambda0 dhat(S) }
                  = max_{e in E*} kappa(J(e)) / dhat(J(e))          (Lemma 3)
    and E* is the set of edges attaining Lambda0 = min_e chat_e/dhat(J(e)).
    E* and the values kappa(J(e))/dhat(J(e)) are evaluated in exact rational arithmetic
    for the floating-point data, so no tie is created or lost by rounding.
    Returns (kappa_bar, J(e) of the maximising edge, Lambda0); with exact=True the
    first and last entries are Fractions."""
    L0, Estar, DJ = static_tight_edges(net, rtol)
    if rtol is not None:
        vals = [kappa(net, net.B[e]) / DJ[e] for e in Estar]
        k = int(np.argmax(vals))
        return float(vals[k]), net.B[Estar[k]].copy(), L0
    vals = [_kappa_exact(net, net.B[e]) / _dhat_exact(net, net.B[e]) for e in Estar]
    k = max(range(len(vals)), key=lambda i: vals[i])
    if exact:
        return vals[k], net.B[Estar[k]].copy(), _static_exact(net)[0]
    return float(vals[k]), net.B[Estar[k]].copy(), L0


def asymptotic_threshold(net, kb=None, exact=False):
    """Smallest T0 with Delta(T) = kappa_bar / T for all T >= T0 (fixed rates,
    Lambda0 <= 1), by enumeration of all subsets (small |J| only):
        T0 = max_{S not tight} (kappa(S)/dhat(S) - kappa_bar) / (f(S)/dhat(S) - Lambda0).
    Tightness (f(S)/dhat(S) = Lambda0) and the signs are decided in exact rational
    arithmetic for the floating-point data; subsets with infinite rank never bind.
    A float kb is ignored in favour of the exact kappa_bar (kept for compatibility)."""
    from .theorem1 import all_subsets
    kbx, _, _ = kappa_bar(net, exact=True)
    L0 = None
    rows = []
    for S in all_subsets(net.J):
        fS = _f_exact(net, S)
        if fS is None:
            continue
        dS = _dhat_exact(net, S)
        r = fS / dS
        rows.append((S, r, dS))
        L0 = r if L0 is None or r < L0 else L0
    best = Fraction(0)
    for S, r, dS in rows:
        gap = r - L0
        if gap > 0:
            num = _kappa_exact(net, S) / dS - kbx
            if num > 0 and num / gap > best:
                best = num / gap
    return best if exact else float(best)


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
            Ak = U[net.tau[U] >= net.tau[k]]
            lo = max(lo, net.tau[k] + net.Dhat[Ak].sum() / net.chat[e])
    DJ = net.B @ net.Dhat
    fin = np.isfinite(net.chat)
    hi = net.tau.max() + np.max(DJ[fin] / net.chat[fin])
    return float(lo), float(hi)
