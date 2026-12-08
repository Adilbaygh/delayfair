"""Stress test of the bottleneck-set check of Algorithm 1 (Step 6, v1.2.7).

Compares `dinkelbach_mincut` with the exact minimum ratio and the exact largest
minimiser S* (all subsets, rational arithmetic for the represented floats):

  Family A  the network of the fifth review (users A, B with demand d behind a branch of
            capacity 2d(1 - k 1e-13), user C with demand 1000, head 2000) for
            d = 1e-16 ... 1e-3 and several capacities of C and of the terminals of A, B;
  Family B  400 random trees with demands spanning 16 orders of magnitude, in 70% of
            them one edge capacity set so that its subtree is tight at lambda_0.

Reported: intervals containing lambda*, closed intervals, closed intervals with
lambda_bar <= 1 and a verified set, violations of Phi_T(S)/Dhat(S) <= lambda_bar + 2 eps
for closed intervals, and S == S*.  Not part of run_all.ps1 (about 3 minutes).
Run:  python scripts/stress_set_check.py
"""
import json
import math
import os
import random
import sys
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from delayfair import Network, dinkelbach_mincut  # noqa: E402
from delayfair.generators import random_tree  # noqa: E402
from delayfair.theorem1 import _phi_exact, _ratio, all_subsets  # noqa: E402

EPS = Fraction(1, 10 ** 12)


def exact_ratio(net, T, S):
    num = _phi_exact(net, T, S)
    if num == math.inf:
        return None
    return num / sum((Fraction(float(d)) for d in net.Dhat[S]), Fraction(0))


def exact_min(net, T):
    best, sets = None, []
    for S in all_subsets(net.J):
        r = exact_ratio(net, T, S)
        if r is None:
            continue
        if best is None or r < best:
            best, sets = r, [S]
        elif r == best:
            sets.append(S)
    return best, np.any(sets, axis=0)


def new_stats():
    return {"instances": 0, "interval_contains_lambda*": 0, "closed": 0,
            "closed_lambda_bar<=1": 0, "closed_lambda_bar<=1_set_verified": 0,
            "closed_set_ratio_above_lambda_bar+2eps": 0, "lambda_bar<=1": 0,
            "S_equals_S*": 0, "max_excess_verified": 0.0}


def check(net, T, st):
    lb, Sx = exact_min(net, T)
    dk = dinkelbach_mincut(net, T)
    lstar = min(Fraction(1), lb)
    st["instances"] += 1
    st["interval_contains_lambda*"] += int(
        Fraction(dk["lower"]) <= lstar * (1 + EPS) and Fraction(dk["upper"]) >= lstar * (1 - EPS))
    st["closed"] += int(dk["certified"])
    rS = exact_ratio(net, T, dk["S"])
    if lb <= 1:
        st["lambda_bar<=1"] += 1
        st["S_equals_S*"] += int(dk["S"].tolist() == Sx.tolist())
        if dk["certified"]:
            st["closed_lambda_bar<=1"] += 1
            st["closed_lambda_bar<=1_set_verified"] += int(dk["set_verified"])
            st["closed_set_ratio_above_lambda_bar+2eps"] += int(rS - lb > 2 * EPS)
        if dk["set_verified"]:
            st["max_excess_verified"] = max(st["max_excess_verified"], float(rS - lb))


def branch_net(d, k, capC, capAB):
    parent = {"r": None, "h": "r", "ab": "h", "A": "ab", "B": "ab", "C": "h"}
    cap = {"h": 2000.0, "ab": 2 * d * (1 - k * 1e-13), "A": capAB, "B": capAB, "C": capC}
    one = {e: 1.0 for e in cap}
    zero = {e: 0.0 for e in cap}
    return Network(parent, cap, one, zero, {"A": "A", "B": "B", "C": "C"},
                   {"A": d, "B": d, "C": 1000.0})


def main():
    out = {}
    st = new_stats()
    for d in (1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-3):
        for k in (0, 1, 4, 20, -1):
            for capC in (1100.0, 1000.0, 999.0, 1500.0, 1100.0 + 2 * d):
                for capAB in (math.inf, d, 2 * d):
                    check(branch_net(d, k, capC, capAB), 1.0, st)
    out["family_A_fifth_review_network"] = st
    print("Family A:", st)

    st = new_stats()
    rng = random.Random(5)
    n = 0
    while n < 400:
        net = random_tree(rng.randint(4, 12), rng, head=True, dt=0.05)
        if not 2 <= net.J <= 8:
            continue
        net = net.copy_with(D=np.array([10 ** rng.uniform(-14, 2) for _ in range(net.J)]))
        T = float(net.tau.max()) + 1.0
        if rng.random() < 0.7:                    # force a tie at lambda_0
            lam0 = _ratio(net, T, np.ones(net.J, dtype=bool))
            e = rng.randrange(net.E)
            if net.B[e].any() and np.isfinite(lam0):
                c = net.c.copy()
                c[e] = lam0 * net.Dhat[net.B[e]].sum() / T * net.pi[e]
                net = net.copy_with(c=c)
        check(net, T, st)
        n += 1
    out["family_B_random_trees"] = st
    print("Family B:", st)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "stress_set_check.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
