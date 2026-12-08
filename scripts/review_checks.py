"""Computational check of the reviewer's and the audit's remarks.

Every check prints what the remark claims, what the mathematics gives (exact
rational arithmetic where it matters) and what the package returns.
Writes results/review_checks.json.
Run:  python scripts/review_checks.py
"""
import json
import math
import os
import random
import sys
from fractions import Fraction as Fr
from itertools import combinations

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import delayfair.theorem1 as t1  # noqa: E402
from delayfair import (Network, bounds, dinkelbach_mincut, kappa_bar, lambda_star,  # noqa: E402
                       leximin, solve_lp)
from delayfair.generators import random_tree  # noqa: E402

OUT = {}


# ---------------------------------------------------------------- exact helpers
def star(head_cap, caps, demands, delays=None, head_delay=0, name="star"):
    """Head edge h feeding terminal edges u0, u1, ... (efficiency 1)."""
    J = len(caps)
    delays = delays or [0] * J
    parent = {"r": None, "h": "r"}
    cap, eta, tau = {"h": head_cap}, {"h": 1.0}, {"h": head_delay}
    un, dem = {}, {}
    for j in range(J):
        v = f"u{j}"
        parent[v] = "h"
        cap[v], eta[v], tau[v] = caps[j], 1.0, delays[j]
        un[v], dem[v] = v, demands[j]
    return Network(parent, cap, eta, tau, un, dem, name=name)


def exact_star(head_cap, caps, demands, delays, T):
    """Exact (Fraction) min-ratio, maximal minimiser and per-set ratios for a star."""
    J = len(caps)
    hc = Fr(head_cap)
    caps = [Fr(c) for c in caps]
    dem = [Fr(d) for d in demands]
    th = [Fr(T) - Fr(t) for t in delays]

    def f(S):
        return min(hc, sum((caps[j] for j in S), Fr(0)))

    def phi(S):
        vt = sorted(set(th[j] for j in S))
        out, prev = Fr(0), Fr(0)
        for v in vt:
            out += (v - prev) * f([j for j in S if th[j] >= v])
            prev = v
        return out
    best, sets = None, []
    for k in range(1, J + 1):
        for S in combinations(range(J), k):
            r = phi(S) / sum(dem[j] for j in S)
            if best is None or r < best:
                best, sets = r, [set(S)]
            elif r == best:
                sets.append(set(S))
    Smax = set().union(*sets)
    return best, sorted(Smax)


def count_maxflows(fn, *a, **kw):
    """Run fn and count the max-flow (_max_flow) calls it makes."""
    calls = {"n": 0}
    orig = t1._max_flow

    def wrapped(*aa, **kk):
        calls["n"] += 1
        return orig(*aa, **kk)
    t1._max_flow = wrapped
    try:
        res = fn(*a, **kw)
    finally:
        t1._max_flow = orig
    return res, calls["n"]


def record(key, claim, exact, code, ok, note=""):
    OUT[key] = {"claim": claim, "exact": exact, "code": code, "code_correct": bool(ok),
                "note": note}
    flag = "OK " if ok else "BUG"
    print(f"[{flag}] {key}: exact={exact}  code={code}  {note}")


# ---------------------------------------------------------------- A1. kappa_bar probe
def check_kappa_bar_probe():
    # rates 1,1; head 2; a: cap 0.5, delay 0; b: cap 0.500025, delay 1
    net = star(2.0, [0.5, 0.500025], [1.0, 1.0], delays=[0, 1])
    # exact: Lambda0 = min(2/2, 0.5/1, 0.500025/1) = 0.5 attained only by edge a,
    # whose subtree {a} has no delay -> kappa_bar = kappa({a})/1 = 0
    kb, S, L0 = kappa_bar(net)
    record("A1_kappa_bar_probe", "kappa_bar should be 0 (audit)", 0.0, float(kb),
           abs(kb) < 1e-12, f"selected set {list(np.nonzero(S)[0])}")


# ---------------------------------------------------------------- A2. scale invariance
def check_dinkelbach_scaling():
    for scale in (1.0, 1e-6, 1e-12, 1e6):
        net = star(10 * scale, [0.1 * scale, 0.9 * scale], [1 * scale, 1 * scale])
        ex, Smax = exact_star(10, [Fr(1, 10), Fr(9, 10)], [1, 1], [0, 0], 1)
        dk = dinkelbach_mincut(net, 1.0)
        lp = solve_lp(net, 1.0)["lam"]
        lev, _ = leximin(net, 1.0)
        ok = (abs(dk["ratio"] - float(ex)) < 1e-9 and abs(lp - float(ex)) < 1e-9
              and abs(lev[1] - 0.9) < 1e-6)
        record(f"A2_scale_{scale:g}", "lambda and leximin invariant to units (audit)",
               {"lambda": float(ex), "leximin": [0.1, 0.9]},
               {"dinkelbach": dk["ratio"], "lp": lp, "leximin": [float(x) for x in lev]}, ok)


# ---------------------------------------------------------------- A3. tied bottlenecks
def check_tied_bottlenecks():
    caps, dem = [7, 1, 100], [525, 75, 1]
    net = star(1000.0, [float(c) for c in caps], [float(d) for d in dem])
    ex, Smax = exact_star(1000, caps, dem, [0, 0, 0], 1)
    dk = dinkelbach_mincut(net, 1.0)
    got = sorted(np.nonzero(dk["S"])[0].tolist())
    record("A3_tied_bottlenecks", "maximal bottleneck set {0,1} (audit)",
           {"ratio": str(ex), "S*": Smax}, {"ratio": dk["ratio"], "S*": got}, got == Smax)


# ---------------------------------------------------------------- A4. max-flow count
def check_maxflow_count(n=300):
    rng = random.Random(20261208)
    worst, worst_J, viol = 0, 0, 0
    k = 0
    while k < n:
        net = random_tree(rng.randint(4, 17), rng, head=True, dt=0.05)
        if not (2 <= net.J <= 11) or net.tau.max() >= 9.95:
            continue
        L0 = bounds(net, 10.0)["Lambda0"]
        net = net.copy_with(D=net.D * L0 / rng.uniform(0.3, 1.4))
        res, calls = count_maxflows(dinkelbach_mincut, net, 10.0)
        worst = max(worst, calls)
        viol += int(calls > net.J)
        if calls > net.J:
            worst_J = max(worst_J, calls - net.J)
        k += 1
    record("A4_maxflow_calls", "actual max-flow calls may exceed |J| (audit)",
           "<= |J| by Theorem 1(iii)", {"max calls": worst, "cases calls > |J|": viol}, viol == 0)


# ------------------------------------------- B. rev2 re-review: interval certificate
def check_interval_certificate():
    cases = [("B1_absolute_floor", [1e-15, 0.9], [1e-14, 1.0], 0.1, [0]),
             ("B2_near_tie_1e-14", [0.5, 0.5 + 1e-14], [1.0, 1.0], 0.5, [0])]
    for key, caps, dem, lam, Sx in cases:
        net = star(2.0, caps, dem)
        dk = dinkelbach_mincut(net, 1.0)
        got = sorted(np.nonzero(dk["S"])[0].tolist())
        ok = (dk["certified"] and dk["lower"] <= lam * (1 + 1e-12)
              and dk["upper"] >= lam * (1 - 1e-12) and dk["upper"] - dk["lower"] <= 1e-12
              and set(Sx) <= set(got))
        record(key, "certified interval in satisfaction units contains lambda* (rev2)",
               {"lambda*": lam, "S*": Sx},
               {"lower": dk["lower"], "upper": dk["upper"], "S": got,
                "certified": bool(dk["certified"])}, ok,
               "S is an eps-bottleneck set (numerical candidate) below resolution")
    for scale in (1.0, 2.0 ** 30):                 # C1: short positive window (rev3)
        net = Network(parent={"r": None, "a": "r"}, cap={"a": 1.0 / scale},
                      eta={"a": 1.0}, tau={"a": (1.0 - 2.0 ** -31) * scale},
                      user_node={"a": "a"}, demand={"a": 2.0 ** -30})
        dk = dinkelbach_mincut(net, scale)
        ok = dk["certified"] and dk["lower"] <= 0.5 <= dk["upper"]
        record(f"C1_short_window_unit_{scale:g}", "window T - tau = 2^-31 kept (rev3)",
               0.5, {"lower": dk["lower"], "upper": dk["upper"]}, ok)


# ---------------------------------------------------------------- R1. concavity domain
def check_concavity_domain():
    net = star(np.inf, [1.0], [1.0], delays=[1.0])   # one user, unit cap/demand/delay
    Ts = [0.5, 1.0, 1.5, 2.0, 3.0]
    lam = [lambda_star(net, T) for T in Ts]
    formula = [min(1, max(0, T - 1)) for T in Ts]
    # slope from 0.5->1 is 0, from 1->1.5 is 1: not concave on (0, inf)
    record("R1_concavity_domain", "lambda*(T)=min{1,max{0,T-1}} not concave on T>0 (reviewer)",
           formula, lam, np.allclose(lam, formula),
           "remark is correct: concavity only on T > tau_max")


# ---------------------------------------------------------------- R2. log sharpness
def geometric_family(n, R, a=1.0):
    th = [a * R ** ((k) / (n - 1)) for k in range(n)]
    D = [2 * a] + [2 * (th[k] - th[k - 1]) for k in range(1, n)]
    T = th[-1]
    delays = [T - t for t in th]
    return star(1.0, [1.0] * n, D, delays=delays), T


def check_log_sharpness():
    rows = []
    ok = True
    for R in (math.e, 10.0, 100.0):
        for n in (2, 5, 10, 50, 200):
            net, T = geometric_family(n, R)
            lam = solve_lp(net, T)["lam"]
            b = bounds(net, T)
            rho_n = 1 + (n - 1) * (1 - R ** (-1 / (n - 1)))
            ratio = lam / b["Lambda_low"]
            rows.append({"R": R, "n": n, "lambda*": lam, "Lambda_up": b["Lambda_up"],
                         "ratio": ratio, "rho_n": rho_n, "rho_code": b["rho"],
                         "1+lnR": 1 + math.log(R), "rho_log_code": b["rho_log"]})
            ok &= abs(lam - 0.5) < 1e-9 and abs(ratio - rho_n) < 1e-9 and abs(b["rho"] - rho_n) < 1e-9
    OUT["R2_log_sharpness"] = {"claim": "rho_n -> 1+ln R for fixed window ratio R (reviewer)",
                               "rows": rows, "confirmed": bool(ok)}
    print(f"[{'OK ' if ok else 'BAD'}] R2_log_sharpness: n=200, R=100: ratio="
          f"{rows[-1]['ratio']:.5f}, 1+lnR={1 + math.log(100):.5f}")


# ---------------------------------------------------------------- R3. sensitivity with min
def check_sensitivity_min(n=300):
    rng = random.Random(7)
    worst_max, worst_min, k = 0.0, 0.0, 0
    while k < n:
        net = random_tree(rng.randint(4, 17), rng, head=True, dt=0.05)
        T = 10.0
        if not (2 <= net.J <= 11) or net.tau.max() >= T - 0.05:
            continue
        L0 = bounds(net, T)["Lambda0"]
        net = net.copy_with(D=net.D * L0 / rng.uniform(0.3, 1.4))
        te2 = np.clip(net.tau_e * np.array([rng.uniform(0.6, 1.4) for _ in range(net.E)]), 0, None)
        net2 = net.copy_with(tau_e=te2)
        if net2.tau.max() >= T - 1e-6:
            continue
        delta = float(np.max(np.abs(net2.tau - net.tau)))
        if delta == 0:
            continue
        r1, r2 = dinkelbach_mincut(net, T)["ratio"], dinkelbach_mincut(net2, T)["ratio"]
        that = max(net.tau.max(), net2.tau.max())
        worst_max = max(worst_max, abs(r1 - r2) / (delta * max(r1, r2) / (T - that)))
        worst_min = max(worst_min, abs(r1 - r2) / (delta * min(r1, r2) / (T - that)))
        k += 1
    OUT["R3_sensitivity_min"] = {"claim": "max can be replaced by min (reviewer)",
                                 "max_ratio_to_old_bound": worst_max,
                                 "max_ratio_to_new_bound": worst_min,
                                 "confirmed": bool(worst_min <= 1 + 1e-9)}
    print(f"[{'OK ' if worst_min <= 1 + 1e-9 else 'BAD'}] R3_sensitivity_min: "
          f"|d|/bound(max)={worst_max:.4f}, |d|/bound(min)={worst_min:.4f}")


# ---------------------------------------------------------------- R4. warm-start limits
def check_warm_start():
    # head: delay 1, capacity 1; two outlets without delay; T = 1.5; replan at s0 = 0.5
    # (physical time 0.5 = source time 0.5); 0.5 in transit was assigned to A.
    net = star(1.0, [np.inf, np.inf], [0.25, 0.25], delays=[0, 0], head_delay=1.0)
    frozen = solve_lp(net, 1.5, s0=0.5, committed=[0.5, 0.0])["lam"]
    # re-routing the water in transit at the node: any split of 0.5 is allowed
    rerouted = min(1.0, 0.5 / 0.5)
    lam0 = solve_lp(net, 1.5)["lam"]
    OUT["R4_warm_start"] = {"claim": "frozen past gives 0 for B, re-routing gives 1 (reviewer)",
                            "lambda_cold_start": lam0, "lambda_frozen": frozen,
                            "lambda_rerouted": rerouted,
                            "confirmed": bool(abs(frozen) < 1e-12 and rerouted == 1.0)}
    print(f"[OK ] R4_warm_start: cold={lam0:.3f}, frozen={frozen:.3f}, rerouted={rerouted:.3f}")


# ---------------------------------------------------------------- R5. unscaled LP
def lp_volume_units(net, T):
    """The LP of Theorem 1(i) written in raw volume units (no scaling)."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    _, ell, A = t1.layers(net, T)
    var = {(j, m): None for m in range(len(ell)) for j in range(net.J) if A[m, j]}
    for i, k in enumerate(var):
        var[k] = i
    nv = len(var) + 1
    rows, cols, vals, rhs, r = [], [], [], [], 0
    for j in range(net.J):
        for m in range(len(ell)):
            if (j, m) in var:
                rows.append(r); cols.append(var[(j, m)]); vals.append(-1.0)
        rows.append(r); cols.append(nv - 1); vals.append(net.Dhat[j]); rhs.append(0.0); r += 1
    for e in range(net.E):
        if not np.isfinite(net.chat[e]):
            continue
        U = np.nonzero(net.B[e])[0]
        for m in range(len(ell)):
            ks = [var[(j, m)] for j in U if (j, m) in var]
            if ks:
                for k in ks:
                    rows.append(r); cols.append(k); vals.append(1.0)
                rhs.append(net.chat[e] * ell[m]); r += 1
    Aub = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    c = np.zeros(nv); c[-1] = -1
    res = linprog(c, A_ub=Aub, b_ub=np.array(rhs), bounds=[(0, None)] * (nv - 1) + [(0, 1)],
                  method="highs")
    x = res.x
    resid = np.maximum(Aub @ x - np.array(rhs), 0)
    rel = resid / np.maximum(1, np.abs(np.array(rhs)))
    return res.status, float(x[-1]), float(resid.max()), float(rel.max())


def check_unscaled_lp():
    from delayfair import Network as N
    d = os.path.join(ROOT, "data", "gaj_representative")
    rows = []
    for kind in ("dynamic", "kinematic"):
        net = N.from_csv(os.path.join(d, "edges.csv"), os.path.join(d, "users.csv"),
                         delay_kind=kind, round_to=1 / 1440)
        rate = net.D / 10.0
        for T in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
            nT = net.copy_with(D=rate * T)
            st, lam_v, ra, rr = lp_volume_units(nT, T)
            lam_s = solve_lp(nT, T)["lam"]
            lam_c = dinkelbach_mincut(nT, T)["lam"]
            rows.append({"delay": kind, "T": T, "status": st, "lambda_volume_LP": lam_v,
                         "lambda_scaled_LP": lam_s, "lambda_mincut": lam_c,
                         "abs_resid": ra, "rel_resid": rr,
                         "err_volume_LP": abs(lam_v - lam_c), "err_scaled_LP": abs(lam_s - lam_c)})
    worst = max(rows, key=lambda r: r["err_volume_LP"])
    OUT["R5_unscaled_lp"] = {"claim": "HiGHS 'wrong optimal' needs evidence (reviewer)",
                             "rows": rows, "worst": worst}
    print(f"[INFO] R5_unscaled_lp: worst volume-unit LP error {worst['err_volume_LP']:.2e} "
          f"(T={worst['T']}, {worst['delay']}, status {worst['status']}, "
          f"max abs residual {worst['abs_resid']:.2e}); scaled LP max error "
          f"{max(r['err_scaled_LP'] for r in rows):.1e}")


# ---------------------------------------------------------------- R6. kappa_bar identity
def check_kappa_bar_identity(n=300):
    """kappa_bar(definition over all S) == max_{e in E*} kappa(J(e))/dhat(J(e))."""
    from delayfair import all_subsets, kappa, rank_f
    rng = random.Random(11)
    worst, k, ties = 0.0, 0, 0
    while k < n:
        net = random_tree(rng.randint(4, 14), rng, head=True, dt=0.05)
        if not (2 <= net.J <= 10):
            continue
        # integer data -> exact ties are frequent and exactly representable
        c = np.round(net.c * 4) / 4
        c[np.isinf(net.c)] = np.inf
        net = net.copy_with(c=np.maximum(c, 0.25), D=np.round(net.D * 4) / 4 + 0.25)
        dh = net.Dhat
        S = all_subsets(net.J)
        fS, kS, dS = rank_f(net, S), kappa(net, S), S @ dh
        L0 = float(np.min(fS / dS))
        tight = np.abs(fS - L0 * dS) <= 1e-12 * np.maximum(1, fS)
        kb_def = float(np.max(kS[tight] / dS[tight]))
        DJ = net.B @ dh
        fin = np.isfinite(net.chat)
        stat = np.where(fin, net.chat / DJ, np.inf)
        Es = np.nonzero(np.abs(stat - L0) <= 1e-12 * max(1, L0))[0]
        ties += int(len(Es) > 1)
        kb_id = max(kappa(net, net.B[e]) / DJ[e] for e in Es)
        worst = max(worst, abs(kb_def - kb_id))
        k += 1
    OUT["R6_kappa_bar_identity"] = {"claim": "finite formula for kappa_bar (audit)",
                                    "trials": n, "trials_with_tied_edges": ties,
                                    "max_abs_diff": worst, "confirmed": bool(worst < 1e-9)}
    print(f"[{'OK ' if worst < 1e-9 else 'BAD'}] R6_kappa_bar_identity: max diff {worst:.2e}, "
          f"{ties} trials with several tight edges")


# ------------------------------------- R7. fifth review: closed interval vs. returned set
def check_closed_interval_set():
    """Head 2000; branch of capacity 2d(factor) to A, B (infinite terminal capacities,
    demands d = 1e-10); C with capacity 1100 and demand 1000; T = 1, no losses/delays.
    Exactly lambda_bar = factor (ratio of {A, B}) while the ratio of J is 1.1."""
    d = 1e-10
    for key, factor in (("R7_set_check_branch_2d", 1.0),
                        ("R7_set_check_branch_2d(1-4e-13)", 1 - 4e-13)):
        parent = {"r": None, "h": "r", "ab": "h", "A": "ab", "B": "ab", "C": "h"}
        cap = {"h": 2000.0, "ab": 2 * d * factor, "A": math.inf, "B": math.inf,
               "C": 1100.0}
        one = {k: 1.0 for k in cap}
        zero = {k: 0.0 for k in cap}
        net = Network(parent, cap, one, zero, {"A": "A", "B": "B", "C": "C"},
                      {"A": d, "B": d, "C": 1000.0})
        lam_ex = Fr(2 * d * factor) / (2 * Fr(d))        # exact, represented floats
        dk = dinkelbach_mincut(net, 1.0)
        got = [u for u, s in zip(net.users, dk["S"]) if s]
        ok = (dk["certified"] and dk["set_verified"] and got == ["A", "B"]
              and Fr(dk["lower"]) <= lam_ex <= Fr(dk["upper"]))
        record(key, "a closed interval must not verify S = J (ratio 1.1) (fifth review)",
               {"lambda_bar": float(lam_ex), "S*": ["A", "B"]},
               {"lower": dk["lower"], "upper": dk["upper"], "S": got, "ratio": dk["ratio"],
                "certified": dk["certified"], "set_verified": dk["set_verified"],
                "max_flows": dk["iters"]}, ok,
               "v1.2.6 returned S = J, ratio 1.09999999999998, certified")


def main():
    check_kappa_bar_probe()
    check_dinkelbach_scaling()
    check_tied_bottlenecks()
    check_maxflow_count()
    check_interval_certificate()
    check_concavity_domain()
    check_log_sharpness()
    check_sensitivity_min()
    check_warm_start()
    check_unscaled_lp()
    check_kappa_bar_identity()
    check_closed_interval_set()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "review_checks.json"), "w", encoding="utf-8") as fh:
        json.dump(OUT, fh, indent=1, default=float)
    bugs = [k for k, v in OUT.items() if v.get("code_correct") is False]
    print("code defects found:", bugs if bugs else "none")


if __name__ == "__main__":
    main()
