"""Independent physical-time simulation of a source-time schedule (check of Lemma 1).

The source injects, for every user j, the rate v_j(s) (source units = physical units
at the root).  Each edge is a pure delay line with loss: out(t) = eta_e * in(t - tau_e).
At every node a user's water is routed to the child edge on that user's path.
We verify, in PHYSICAL time and with physical capacities c_e:
    total inflow of each edge <= c_e          for all t
    delivered volume V_j within [0, T]  >= lambda * D_j
Edge delays must be integer multiples of dt (the data are rounded accordingly).
"""
from __future__ import annotations

import numpy as np


def _step_volumes(bounds, rates_j, dt, K):
    """Exact volume injected in each step [k dt, (k+1) dt) by a piecewise-constant
    rate given on intervals (bounds[m], bounds[m+1]]."""
    grid = np.arange(K + 1) * dt
    # cumulative volume function at grid points
    cum_b = np.concatenate([[0.0], np.cumsum(rates_j * np.diff(bounds))])
    cum = np.interp(grid, bounds, cum_b, left=0.0, right=cum_b[-1])
    return np.diff(cum)


def simulate(net, T, lp_res, dt):
    d = np.rint(net.tau_e / dt).astype(int)
    if np.max(np.abs(d * dt - net.tau_e)) > 1e-9 * max(1, net.tau_e.max()):
        raise ValueError("edge delays must be multiples of dt")
    K = int(np.ceil(T / dt - 1e-12)) + 1
    bounds = lp_res["bounds"]
    J = net.J
    inj = np.zeros((J, K))
    for j in range(J):
        inj[j] = _step_volumes(bounds, lp_res["rates"][j], dt, K) / dt  # mean rate
    inflow = {}   # edge -> (users, matrix of per-user inflow rates over physical steps)
    max_ratio = 0.0
    delivered = np.zeros(J)
    for e in range(net.E):  # BFS order: parent before child
        U = np.nonzero(net.B[e])[0]
        p = net.edge_parent[e]
        if p < 0:
            q = inj[U].copy()
        else:
            Up, Qp = inflow[p]
            pos = {u: i for i, u in enumerate(Up)}
            Qp_rows = Qp[[pos[u] for u in U]]
            q = np.zeros_like(Qp_rows)
            dp = d[p]
            if dp < K:
                q[:, dp:] = net.eta[p] * Qp_rows[:, :K - dp]
        inflow[e] = (U, q)
        if np.isfinite(net.c[e]):
            max_ratio = max(max_ratio, float(q.sum(axis=0).max() / net.c[e]))
        if net.terminal[e]:
            j = U[0]
            out = np.zeros(K)
            if d[e] < K:
                out[d[e]:] = net.eta[e] * q[0, :K - d[e]]
            nT = int(round(T / dt))
            delivered[j] = out[:nT].sum() * dt
    return {"max_cap_ratio": max_ratio, "V": delivered,
            "sat": delivered / net.D}
