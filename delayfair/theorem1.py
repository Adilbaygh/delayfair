"""Theorem 1 (strengthened): exact delay-aware guarantee lambda*(T).

Contents
  rank_f            laminar rank f(R) (vectorised over many sets R)
  phi_T, kappa      Phi_T(S) and the T-independent delay loss kappa(S),
                    Phi_T(S) = T f(S) - kappa(S)    (Theorem 1*, part (b))
  solve_lp          the LP of Theorem 1 (i), with an optional warm start
                    (replanning at source time s0 with already committed volumes)
  cut_bruteforce    min over all S of Phi_T(S)/Dhat(S)       (Theorem 1 (ii))
  dinkelbach_mincut exact lambda* and the maximal bottleneck set S* with at most |J|
                    max-flow computations on the time-expanded network (Theorem 1*, (d))
  leximin           lexicographically max-min satisfaction vector (progressive filling)
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

TOL = 1e-9   # used only by the progressive filling (Algorithm 2), not for times


# ---------------------------------------------------------------- laminar rank
def rank_f(net, R):
    """f(R) for a boolean array R of shape (J,) or (n, J). Returns scalar or (n,)."""
    R = np.asarray(R, dtype=bool)
    single = R.ndim == 1
    R2 = R[None, :] if single else R
    n = R2.shape[0]
    fe = np.zeros((net.E, n))
    term_user = {e: j for j, e in enumerate(net.user_edge)}
    for e in net.post_order:
        if net.terminal[e]:
            fe[e] = np.where(R2[:, term_user[e]], net.chat[e], 0.0)
        else:
            s = fe[net.children_edges[e]].sum(axis=0)
            fe[e] = np.minimum(net.chat[e], s)
    out = fe[net.root_edges].sum(axis=0)
    return float(out[0]) if single else out


def layers(net, T, s0=0.0):
    """Breakpoints s0 = vt_0 < vt_1 < ... < vt_M of distinct deadlines > s0,
    lengths ell_m and activity matrix A[m, j] = (theta_j >= vt_m)."""
    th = net.theta(T)
    # exact comparisons: every strictly positive window is kept, only deadlines
    # that are equal as floating-point numbers are merged (no time tolerance,
    # so the result does not depend on the unit of time)
    vt = np.unique(th[th > s0])
    bounds = np.concatenate([[s0], vt])
    ell = np.diff(bounds)
    A = th[None, :] >= vt[:, None]
    return bounds, ell, A


def phi_T(net, T, S):
    """Phi_T(S) = sum_m ell_m f(S cap A_m); S boolean (J,) or (n,J)."""
    S = np.asarray(S, dtype=bool)
    single = S.ndim == 1
    S2 = S[None, :] if single else S
    _, ell, A = layers(net, T)
    out = np.zeros(S2.shape[0])
    for m in range(len(ell)):
        out += ell[m] * rank_f(net, S2 & A[m][None, :])
    return float(out[0]) if single else out


def kappa(net, S):
    """kappa(S) = int_0^inf [f(S) - f(S cap {tau_j <= u})] du  (T-independent)."""
    S = np.asarray(S, dtype=bool)
    single = S.ndim == 1
    S2 = S[None, :] if single else S
    u = np.unique(np.concatenate([[0.0], net.tau]))
    fS = rank_f(net, S2)
    out = np.zeros(S2.shape[0])
    for k in range(len(u) - 1):
        sub = S2 & (net.tau <= u[k])[None, :]
        out += (u[k + 1] - u[k]) * (fS - rank_f(net, sub))
    return float(out[0]) if single else out


def all_subsets(J):
    """Boolean matrix of all 2^J - 1 non-empty subsets."""
    idx = np.arange(1, 2 ** J)
    return ((idx[:, None] >> np.arange(J)[None, :]) & 1).astype(bool)


def cut_bruteforce(net, T, return_set=False):
    """min{1, min_S Phi_T(S)/Dhat(S)} by enumeration (small J only)."""
    if np.any(net.tau >= T):
        return (0.0, None) if return_set else 0.0
    S = all_subsets(net.J)
    ratio = phi_T(net, T, S) / (S @ net.Dhat)
    k = int(np.argmin(ratio))
    val = min(1.0, float(ratio[k]))
    return (val, S[k]) if return_set else val


# ---------------------------------------------------------------- LP (Theorem 1 (i))
def solve_lp(net, T, s0=0.0, committed=None, lower=None, objective="maxmin",
             target=None, cap_one=True):
    """LP of Theorem 1 (i) in source time.

    Variables y[j, m] >= 0 (source-unit volume sent to j during I_m, only j in A_m)
    and lambda.  Constraints
        sum_m y[j,m] + w_j >= lambda * Dhat_j       (j free)
        sum_m y[j,m] + w_j >= lower_j  * Dhat_j     (j with a fixed level, if `lower`)
        sum_{j in J(e) cap A_m} y[j,m] <= chat_e * ell_m
    Warm start: the window is [s0, theta_j] and w_j (source units) were already
    committed before s0 (paper 1b, "frozen past").  objective="maxmin" maximises
    lambda; objective="user" maximises the volume of user `target` (lambda fixed by
    `lower`).  Returns dict with lam, y (J x M), bounds, ell, rates.
    """
    J = net.J
    w = np.zeros(J) if committed is None else np.asarray(committed, float)
    bounds, ell, A = layers(net, T, s0)
    M = len(ell)
    fin = np.isfinite(net.chat)
    sc = float(net.chat[fin].max())          # rate scale (well-conditioned LP)
    var = {}
    for m in range(M):
        for j in range(J):
            if A[m, j]:
                var[(j, m)] = len(var)
    nv = len(var) + 1
    il = nv - 1
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    fixed = {} if lower is None else dict(lower)
    # demand rows (normalised by Dhat_j): lambda - sum_m (ell_m sc / Dhat_j) x_jm <= w_j/Dhat_j
    for j in range(J):
        for m in range(M):
            if (j, m) in var:
                rows.append(r); cols.append(var[(j, m)]); vals.append(-ell[m] * sc / net.Dhat[j])
        if j in fixed:
            rhs.append(w[j] / net.Dhat[j] - fixed[j])
        else:
            rows.append(r); cols.append(il); vals.append(1.0)
            rhs.append(w[j] / net.Dhat[j])
        r += 1
    # capacity rows in scaled RATES: sum_{j in J(e) cap A_m} x_jm <= chat_e / sc
    for e in range(net.E):
        if not fin[e]:
            continue
        Ue = np.nonzero(net.B[e])[0]
        for m in range(M):
            ks = [var[(j, m)] for j in Ue if (j, m) in var]
            if not ks:
                continue
            for k in ks:
                rows.append(r); cols.append(k); vals.append(1.0)
            rhs.append(net.chat[e] / sc)
            r += 1
    Aub = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    c = np.zeros(nv)
    if objective == "maxmin":
        c[il] = -1.0
    else:
        for m in range(M):
            if (target, m) in var:
                c[var[(target, m)]] = -ell[m] * sc / net.Dhat[target]
    lam_ub = 1.0 if cap_one else None
    bnds = [(0, None)] * (nv - 1) + [(0, lam_ub)]
    res = linprog(c, A_ub=Aub, b_ub=np.array(rhs), bounds=bnds, method="highs")
    if res.status != 0:
        return {"status": res.status, "lam": np.nan if objective == "maxmin" else -np.inf,
                "obj": -np.inf}
    rates = np.zeros((J, M))
    for (j, m), k in var.items():
        rates[j, m] = res.x[k] * sc
    y = rates * ell[None, :]
    obj = -res.fun if objective == "maxmin" else -res.fun * net.Dhat[target]
    return {"status": 0, "lam": float(res.x[il]), "y": y, "bounds": bounds, "ell": ell,
            "rates": rates, "A": A, "obj": obj}


def lambda_star(net, T, **kw):
    """lambda*(T) via the LP (0 if some tau_j >= T, Theorem 1 (iv))."""
    if np.any(net.tau >= T):
        return 0.0
    return solve_lp(net, T, **kw)["lam"]


# ---------------------------------------------------------------- min-cut / Dinkelbach
def _expanded_graph(net, T, lam):
    """Time-expanded network N_T of Lemma 4 with sink arcs lam * Dhat_j.

    All capacities are divided by the unit u = max_e(chat_e) * T (finite edges), so
    the graph is the same for any choice of physical units (scale invariance)."""
    bounds, ell, A = layers(net, T)
    fin = np.isfinite(net.chat)
    unit = float(net.chat[fin].max()) * T
    G = nx.DiGraph()
    M = len(ell)
    for m in range(M):
        G.add_edge("s", ("r", m))                       # infinite
        for e in range(net.E):
            p = net.edge_parent[e]
            tail = ("r", m) if p < 0 else ("n", p, m)
            if fin[e]:
                G.add_edge(tail, ("n", e, m), capacity=net.chat[e] * ell[m] / unit)
            else:
                G.add_edge(tail, ("n", e, m))
        for j in range(net.J):
            if A[m, j]:
                G.add_edge(("n", net.user_edge[j], m), ("u", j))   # infinite
    for j in range(net.J):
        G.add_edge(("u", j), "t", capacity=lam * net.Dhat[j] / unit)
    return G, unit


RTOL_FLOW = 1e-12   # relative tolerance of the residual-reachability test (S candidate only)
ATOL_FLOW = 1e-13   # absolute floor of that test, normalised units (S candidate only)
EPS_SAT = 1e-12     # requested width of the interval, in SATISFACTION units
RND = 1e-13         # relative rounding allowance applied outward to both interval ends


def _schedule_lower(net, T, y):
    """Lower bound on lambda*(T) from a delivery schedule y[j, m] (source-unit volume
    sent to user j during layer m).

    No feasibility tolerance is used: entries outside the admissible windows and
    negative entries are set to zero, and the whole schedule is scaled down by
    s = (1 - RND) min{1, min_(e,m) chat_e ell_m / load_(e,m)}, so that every capacity
    holds.  The scaled schedule is feasible for the model, and
    (1 - RND) s min_j sum_m y_jm / Dhat_j  is returned; RND only absorbs the rounding of
    these few floating-point operations (no directed rounding is used)."""
    _, ell, A = layers(net, T)
    y = np.where(A.T, np.maximum(np.asarray(y, float), 0.0), 0.0)
    s = 1.0
    for e in np.nonzero(np.isfinite(net.chat))[0]:
        Ue = np.nonzero(net.B[e])[0]
        for m in range(len(ell)):
            load = math.fsum(y[Ue, m])          # correctly rounded sum
            if load > 0:
                s = min(s, net.chat[e] * ell[m] / load)
    s *= 1.0 - RND
    vol = np.array([math.fsum(y[j]) for j in range(net.J)])
    return (1.0 - RND) * s * float(np.min(vol / net.Dhat))


def _max_flow(net, T, lam, rtol=RTOL_FLOW):
    """One maximum-flow computation in N_T with sink capacities lam * Dhat_j.

    Returns a dict
      h    = min_S [Phi_T(S) - lam Dhat(S)] in the units of the data;
      S    = users NOT reachable from the super-source in the residual network
             (inclusion-minimal source side = LARGEST minimiser of Phi_T - lam Dhat
             in exact arithmetic, Theorem 1(iii)); with rtol, ATOL_FLOW > 0 this is
             a numerical candidate only;
      sat  = delivered flow / Dhat_j for every user (satisfaction units);
      low  = lower bound on lambda*(T) from the schedule read off the flow
             (_schedule_lower: scaled to satisfy every capacity, no tolerance)."""
    G, unit = _expanded_graph(net, T, lam)
    val, flow = nx.maximum_flow(G, "s", "t",
                                flow_func=nx.algorithms.flow.boykov_kolmogorov)
    seen, stack = {"s"}, ["s"]
    while stack:                                   # residual reachability from s
        u = stack.pop()
        for v, d in G[u].items():                  # forward arcs
            c = d.get("capacity", np.inf)
            f = flow[u][v]
            if v not in seen and (c == np.inf or c - f > rtol * c + ATOL_FLOW):
                seen.add(v); stack.append(v)
        for w in G.predecessors(u):                # backward arcs w -> u carrying flow
            c = G[w][u].get("capacity", np.inf)
            f = flow[w][u]
            ref = c if c != np.inf else 0.0
            if w not in seen and f > rtol * ref + ATOL_FLOW:
                seen.add(w); stack.append(w)
    S = np.array([("u", j) not in seen for j in range(net.J)])
    got = np.array([flow[("u", j)]["t"] for j in range(net.J)])
    _, ell, A = layers(net, T)
    y = np.zeros((net.J, len(ell)))
    for j in range(net.J):
        e = net.user_edge[j]
        for m in range(len(ell)):
            if A[m, j]:
                y[j, m] = flow[("n", e, m)][("u", j)] * unit
    return {"h": val * unit - lam * net.Dhat.sum(), "S": S, "sat": got * unit / net.Dhat,
            "low": _schedule_lower(net, T, y)}


def min_g(net, T, lam):
    """h(lam) and the largest minimiser of Phi_T - lam Dhat (one max-flow)."""
    r = _max_flow(net, T, lam)
    return r["h"], r["S"]


def _phi_exact(net, T, S):
    """Phi_T(S) in exact rational arithmetic for the floating-point data (chat, ell).
    An infinite capacity is kept as the exact symbol oo (None below): oo + x = oo and
    min(c, oo) = c; the result is math.inf only if an unbounded path reaches the root.
    Used for the upper end of the interval of Algorithm 1, so that no small term is
    lost in the laminar recursion."""
    S = np.asarray(S, dtype=bool)
    bounds, _, A = layers(net, T)
    vt = [Fraction(float(b)) for b in bounds]
    term_user = {e: j for j, e in enumerate(net.user_edge)}
    cap = [None if not np.isfinite(c) else Fraction(float(c)) for c in net.chat]
    total = Fraction(0)
    for m in range(len(vt) - 1):
        R = S & A[m]
        if not R.any():
            continue
        fe = [Fraction(0)] * net.E          # None stands for an infinite value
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
        if any(x is None for x in top):
            return math.inf
        total += (vt[m + 1] - vt[m]) * sum(top, Fraction(0))
    return total


def _ratio(net, T, S):
    """Phi_T(S)/Dhat(S), evaluated exactly (infinite capacities included) and rounded
    to the nearest float; the caller widens it by RND."""
    num = _phi_exact(net, T, S)
    if num == math.inf:
        return math.inf
    den = sum((Fraction(float(d)) for d in net.Dhat[S]), Fraction(0))
    return float(num / den)


def dinkelbach_mincut(net, T, eps=EPS_SAT, rtol=RTOL_FLOW):
    """lambda*, a bottleneck set and the number of max-flow calls, with an interval
    in satisfaction units.

    The iteration of Theorem 1(iii) without any perturbation of the parameter:
      lam_0 = Phi_T(J)/Dhat(J);  at lam_k one max-flow gives
        upper bound  lam_k >= lam_bar        (lam_k is the ratio of an explicit set)
        lower bound  L_k <= lambda*(T)       (schedule read off the flow, scaled until
                                              every capacity holds, _schedule_lower);
      stop when lam_k (1 + RND) - L <= eps max{1, lam_k}; the returned interval
      [min{1,L}, min{1, lam_k (1 + RND)}] then has width <= eps.  Otherwise
      lam_{k+1} = Phi_T(S)/Dhat(S) for the residual set S (or, only if rounding spoils
      it, the users with F_j/Dhat_j < lam_k - eps), which is < lam_k.
    With rtol = ATOL_FLOW = eps = RND = 0 and exact arithmetic this is exactly
    Theorem 1(iii) (<= |J| max-flows).  In floating point the interval is a numerical
    enclosure: the lower end comes from an explicitly feasible schedule and the upper
    end from an explicit set, both evaluated in floating point with the outward
    allowance RND (no directed rounding).
      certified = True   ->  the interval is closed: width <= eps;
      certified = False  ->  the interval could not be closed (even with the schedule
                             of the LP solution); `lam` is then the lower end.
    A closed interval does not by itself verify the returned set (fifth review: with
    the LP fallback the interval may close through the cap at one while S is still a
    set with ratio 1.1).  The set is therefore checked separately (Step 6):
      set_verified = True  ->  Phi_T(S)/Dhat(S) <= L + eps max{1,L}, exact rational
                               ratio (an eps-bottleneck set; a numerical candidate
                               for S*);
    if the check fails and L <= 1, one more max-flow at lam_p = min{1, lam (1 + RND)}
    gives two further candidates (its residual set and its deficit set, as in Step 5);
    if the check still fails, S is unresolved (set_verified = False) and the interval
    is kept.  (L > 1 proves lam_bar > 1, i.e. lambda* = 1: no user is a bottleneck
    and the uncapped ratio of S is verified only if the uncapped interval is closed.)
    In exact arithmetic a closed interval with lam_bar <= 1 always yields a verified
    set after at most this one extra max-flow.
    Every max-flow call is counted in `iters`."""
    if np.any(net.tau >= T):                      # exact: some window is empty
        # Phi_T = 0 exactly for the users with an empty window, > 0 for every set
        # containing another user (capacities > 0): the largest minimiser, ratio 0
        return {"lam": 0.0, "ratio": 0.0, "S": np.asarray(net.tau >= T), "iters": 0,
                "chain": [], "certified": True, "set_verified": True,
                "lower": 0.0, "upper": 0.0}
    S = np.ones(net.J, dtype=bool)
    lam = _ratio(net, T, S)
    it, chain, L = 0, [int(S.sum())], 0.0
    certified = False
    while True:
        it += 1
        r = _max_flow(net, T, lam, rtol)
        L = max(L, r["low"])
        tol = eps * max(1.0, lam)
        if lam * (1.0 + RND) - L <= tol:
            certified = True
            Sr = r["S"]
            if Sr.any() and _ratio(net, T, Sr) <= L + tol:
                S = Sr
            break
        # the residual set S' as in Theorem 1(iii); only if rounding spoils it
        # (empty or no strict decrease) the users with a satisfaction deficit
        best, lam_new = None, lam
        for Sc in (r["S"], r["sat"] < lam - eps):
            if Sc.any() and _ratio(net, T, Sc) < lam:
                best, lam_new = Sc, _ratio(net, T, Sc)
                break
        if not lam_new < lam or it >= net.J + 2:    # no progress: LP schedule as lower bound
            lp = solve_lp(net, T)
            if lp["status"] == 0:
                L = max(L, _schedule_lower(net, T, lp["y"]))
            certified = min(1.0, lam * (1.0 + RND)) - min(1.0, L) <= eps
            break
        S, lam = best, lam_new
        chain.append(int(S.sum()))

    # Step 6: separate check of the returned set (exact rational ratio, uncapped)
    def verified(Sc):
        return bool(Sc.any()) and _ratio(net, T, Sc) <= L + eps * max(1.0, L)
    set_verified = verified(S)
    if not set_verified and L <= 1.0:              # one more max-flow at lam_p
        # (L > 1 proves lam_bar > 1: lambda* = 1 and no set has a ratio <= 1)
        lam_p = min(1.0, lam * (1.0 + RND))
        it += 1
        r = _max_flow(net, T, lam_p, rtol)
        L = max(L, r["low"])
        for Sc in (r["S"], r["sat"] < lam_p - eps):    # the first strict decrease,
            if Sc.any() and _ratio(net, T, Sc) < lam:   # as in Step 5
                S, lam = Sc, _ratio(net, T, Sc)
                chain.append(int(S.sum()))
                break
        set_verified = verified(S)
        certified = certified or min(1.0, lam * (1.0 + RND)) - min(1.0, L) <= eps
    certified = bool(certified)
    lo, up = float(min(1.0, L)), float(min(1.0, lam * (1.0 + RND)))
    return {"lam": float(min(1.0, lam)) if certified else lo, "ratio": float(lam), "S": S,
            "iters": it,
            "chain": chain, "certified": certified, "set_verified": bool(set_verified),
            "lower": lo, "upper": up}


# ---------------------------------------------------------------- leximin
def leximin(net, T, tol=1e-7):
    """Lexicographically max-min vector of the satisfaction levels
    s_j = min{1, x_j / Dhat_j} (source-unit volume over source-unit demand; delivery
    above the demand does not count).  Progressive filling (water filling):
      1. maximise the common level t of the free users by the LP of Theorem 1(i),
         the users fixed earlier keeping their levels;
      2. a free user j is blocked if its volume cannot exceed t Dhat_j while all
         other users keep their levels (one LP per free user);
      3. fix the blocked users at t and repeat until all users are fixed.
    Every round fixes at least one user, so there are at most |J| rounds.
    The first round gives lambda* and the maximal bottleneck set S* (Theorem 1(iv)).
    All tests are relative (unit-free).  Returns (levels, rounds)."""
    J = net.J
    level = {}
    rounds = []
    while len(level) < J:
        res = solve_lp(net, T, lower=level)
        t = res["lam"]
        free = [j for j in range(J) if j not in level]
        blocked = []
        if t >= 1 - tol:
            blocked = free
        else:
            trial = dict(level)
            for j in free:
                trial[j] = t
            for j in free:
                trial_j = dict(trial)
                del trial_j[j]
                r = solve_lp(net, T, lower=trial_j, objective="user", target=j,
                             cap_one=False)
                # r["obj"] is the max volume of j; relative (unit-free) comparison
                # with the common level t * Dhat_j
                vol = r["obj"] if r["status"] == 0 else 0.0
                if vol <= t * net.Dhat[j] * (1 + tol):
                    blocked.append(j)
            if not blocked:  # numerical safety
                blocked = free
        for j in blocked:
            level[j] = min(1.0, t)
        rounds.append((t, sorted(blocked)))
    return np.array([level[j] for j in range(J)]), rounds
