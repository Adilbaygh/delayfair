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

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

TOL = 1e-9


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
    vt = np.sort(th[th > s0 + TOL])
    if len(vt):   # merge deadlines that differ only by round-off
        keep = np.concatenate([[True], np.diff(vt) > 1e-9 * max(1.0, abs(T))])
        vt = vt[keep]
    bounds = np.concatenate([[s0], vt])
    ell = np.diff(bounds)
    A = th[None, :] >= vt[:, None] - TOL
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
        sub = S2 & (net.tau <= u[k] + TOL)[None, :]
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
    if np.any(net.tau >= T - TOL):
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
EPS_SAT = 1e-12     # requested width of the certified interval, in SATISFACTION units
FEAS_RTOL = 1e-9    # relative tolerance used to verify capacity/conservation of a flow


def _flow_verified(G, flow, rtol=FEAS_RTOL):
    """Check that `flow` satisfies 0 <= f <= c on every arc and conservation at every
    inner node of N_T, both up to a relative tolerance."""
    bal = {}
    for u, v, d in G.edges(data=True):
        f = flow[u][v]
        c = d.get("capacity", np.inf)
        if f < 0.0 or (c != np.inf and f > c * (1.0 + rtol)):
            return False
        bal.setdefault(u, [0.0, 0.0])[1] += f
        bal.setdefault(v, [0.0, 0.0])[0] += f
    for x, (fin_, fout) in bal.items():
        if x in ("s", "t"):
            continue
        if abs(fin_ - fout) > rtol * max(fin_, fout):
            return False
    return True


def _max_flow(net, T, lam, rtol=RTOL_FLOW):
    """One maximum-flow computation in N_T with sink capacities lam * Dhat_j.

    Returns a dict
      h        = min_S [Phi_T(S) - lam Dhat(S)] in the units of the data;
      S        = users NOT reachable from the super-source in the residual network
                 (inclusion-minimal source side = LARGEST minimiser of Phi_T - lam Dhat
                 in exact arithmetic, Theorem 1(iii)); with rtol, ATOL_FLOW > 0 this is
                 a numerical candidate only;
      sat      = delivered flow / Dhat_j for every user (satisfaction units);
      verified = the flow satisfies the network constraints (relative test FEAS_RTOL).
    If verified, min{1, min_j sat_j} <= lambda*(T) is a certified lower bound."""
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
    return {"h": val * unit - lam * net.Dhat.sum(), "S": S, "sat": got * unit / net.Dhat,
            "verified": _flow_verified(G, flow)}


def min_g(net, T, lam):
    """h(lam) and the largest minimiser of Phi_T - lam Dhat (one max-flow)."""
    r = _max_flow(net, T, lam)
    return r["h"], r["S"]


def _ratio(net, T, S):
    return phi_T(net, T, S) / net.Dhat[S].sum()


def _lp_lower(net, T, rtol=FEAS_RTOL):
    """Lower bound from the LP solution after checking its constraints (relative
    test); -inf if the LP failed or its solution violates a capacity."""
    lp = solve_lp(net, T)
    if lp["status"] != 0:
        return -np.inf
    fin = np.isfinite(net.chat)
    load = net.B[fin] @ lp["rates"]
    if np.any(lp["rates"] < 0) or np.any(load > net.chat[fin, None] * (1.0 + rtol)):
        return -np.inf
    return float(np.min(lp["y"].sum(axis=1) / net.Dhat))


def dinkelbach_mincut(net, T, eps=EPS_SAT, rtol=RTOL_FLOW):
    """lambda*, a bottleneck set and the number of max-flow calls, with a certified
    interval in satisfaction units.

    The iteration of Theorem 1(iii) without any perturbation of the parameter:
      lam_0 = Phi_T(J)/Dhat(J);  at lam_k one max-flow gives
        upper bound  lam_k >= lam_bar        (lam_k is the ratio of an explicit set)
        lower bound  L_k = min_j F_j/Dhat_j  (F = verified feasible flow, L_k <= lam_bar);
      stop when lam_k - L <= eps max{1, lam_k}; then [min{1,L}, min{1,lam_k}] contains
      lambda*(T) and has width <= eps (satisfaction units).  Otherwise
      lam_{k+1} = Phi_T(S)/Dhat(S)
      for the residual set S (or, only if rounding spoils it, the users with
      F_j/Dhat_j < lam_k - eps), which is < lam_k.
    With rtol = ATOL_FLOW = eps = 0 and exact arithmetic this is exactly Theorem 1(iii)
    (<= |J| max-flows).  In floating point:
      certified = True   ->  lower <= lambda*(T) <= upper, upper - lower <= eps, and the
                             returned S satisfies Phi_T(S)/Dhat(S) <= L + eps max{1,L}
                             (an eps-bottleneck set; a numerical candidate for S*);
      certified = False  ->  the interval could not be closed (after an LP fallback whose
                             solution is accepted only if its constraints verify);
                             `lam` is then the certified lower end.
    Every max-flow call is counted in `iters`."""
    if np.any(net.tau >= T - TOL):
        return {"lam": 0.0, "ratio": 0.0, "S": None, "iters": 0, "chain": [],
                "certified": True, "lower": 0.0, "upper": 0.0}
    S = np.ones(net.J, dtype=bool)
    lam = _ratio(net, T, S)
    it, chain, L = 0, [int(S.sum())], 0.0
    certified = False
    while True:
        it += 1
        r = _max_flow(net, T, lam, rtol)
        if r["verified"]:
            L = max(L, float(r["sat"].min()))
        tol = eps * max(1.0, lam)
        if lam - L <= tol:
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
        if not lam_new < lam or it > net.J + 2:    # no progress: verified LP fallback
            L = max(min(L, 1.0), _lp_lower(net, T))   # LP value is capped at 1
            certified = min(1.0, lam) - min(1.0, L) <= eps
            break
        S, lam = best, lam_new
        chain.append(int(S.sum()))
    lo, up = min(1.0, L), min(1.0, lam)
    return {"lam": up if certified else lo, "ratio": lam, "S": S, "iters": it,
            "chain": chain, "certified": certified, "lower": lo, "upper": up}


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
