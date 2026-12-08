"""Regression tests for the defects found by the independent audit and for the
reviewer's mathematical remarks (see scripts/review_checks.py)."""
import math
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delayfair import (Network, all_subsets, bounds, dinkelbach_mincut, kappa,  # noqa: E402
                       kappa_bar, leximin, rank_f, solve_lp)
from delayfair.generators import random_tree  # noqa: E402
from delayfair.theorem1 import phi_T  # noqa: E402


def star(head_cap, caps, demands, delays=None, head_delay=0.0):
    J = len(caps)
    delays = delays or [0.0] * J
    parent = {"r": None, "h": "r"}
    cap, eta, tau = {"h": head_cap}, {"h": 1.0}, {"h": head_delay}
    un, dem = {}, {}
    for j in range(J):
        v = f"u{j}"
        parent[v] = "h"
        cap[v], eta[v], tau[v] = caps[j], 1.0, delays[j]
        un[v], dem[v] = v, demands[j]
    return Network(parent, cap, eta, tau, un, dem)


def test_kappa_bar_audit_probe():
    """True asymptotic constant 0; the former large-horizon routine returned 0.500025."""
    net = star(2.0, [0.5, 0.500025], [1.0, 1.0], delays=[0.0, 1.0])
    kb, S, L0 = kappa_bar(net)
    assert kb == 0.0 and L0 == 0.5 and S.tolist() == [True, False]


def test_kappa_bar_with_two_tight_subtrees():
    """Two statically tight subtrees with different delay losses: kappa_bar is the
    maximum (not the sum or the union average) -- Lemma 3."""
    parent = {"r": None, "h": "r", "p": "h", "q": "h", "a": "p", "b": "p", "c": "q"}
    cap = {"h": 100.0, "p": 2.0, "q": 1.0, "a": 1.0, "b": 1.0, "c": 5.0}
    eta = {k: 1.0 for k in cap}
    tau = {"h": 0.0, "p": 0.0, "q": 3.0, "a": 0.0, "b": 1.0, "c": 0.0}
    net = Network(parent, cap, eta, tau, {"A": "a", "B": "b", "C": "c"},
                  {"A": 1.0, "B": 1.0, "C": 1.0})
    S = all_subsets(3)
    fS, kS, dS = rank_f(net, S), kappa(net, S), S @ net.Dhat
    tight = np.isclose(fS, dS * np.min(fS / dS))
    assert tight.all()          # every non-empty set is statically tight here
    kb_def = float(np.max(kS[tight] / dS[tight]))
    kb, Sk, L0 = kappa_bar(net)
    assert kb_def == pytest.approx(3.0) and kb == pytest.approx(3.0) and L0 == 1.0


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e6, 1e9])
def test_scale_invariance(scale):
    net = star(10 * scale, [0.1 * scale, 0.9 * scale], [scale, scale])
    dk = dinkelbach_mincut(net, 1.0)
    assert dk["ratio"] == pytest.approx(0.1, rel=1e-9)
    assert dk["S"].tolist() == [True, False]
    lev, _ = leximin(net, 1.0)
    assert lev == pytest.approx([0.1, 0.9], rel=1e-6)


def test_tied_bottlenecks_maximal_set():
    net = star(1000.0, [7.0, 1.0, 100.0], [525.0, 75.0, 1.0])
    dk = dinkelbach_mincut(net, 1.0)
    assert dk["ratio"] == pytest.approx(1 / 75)
    assert dk["S"].tolist() == [True, True, False]


def test_maxflow_calls_at_most_J():
    rng = random.Random(3)
    k = 0
    while k < 120:
        net = random_tree(rng.randint(4, 17), rng, head=True, dt=0.05)
        if not (2 <= net.J <= 11) or net.tau.max() >= 9.9:
            continue
        L0 = bounds(net, 10.0)["Lambda0"]
        net = net.copy_with(D=net.D * L0 / rng.uniform(0.3, 1.4))
        dk = dinkelbach_mincut(net, 10.0)
        assert dk["iters"] <= net.J
        assert abs(dk["lam"] - solve_lp(net, 10.0)["lam"]) < 1e-9
        k += 1


@pytest.mark.parametrize("R", [math.e, 10.0, 100.0])
@pytest.mark.parametrize("n", [2, 5, 20])
def test_geometric_family_log_sharpness(R, n):
    th = [R ** (k / (n - 1)) for k in range(n)]
    D = [2.0] + [2 * (th[k] - th[k - 1]) for k in range(1, n)]
    T = th[-1]
    net = star(1.0, [1.0] * n, D, delays=[T - t for t in th])
    lam = solve_lp(net, T)["lam"]
    b = bounds(net, T)
    rho_n = 1 + (n - 1) * (1 - R ** (-1 / (n - 1)))
    assert lam == pytest.approx(0.5) and b["Lambda_up"] == pytest.approx(0.5)
    assert lam / b["Lambda_low"] == pytest.approx(rho_n)
    assert b["rho_log"] == pytest.approx(1 + math.log(R))


# ------------------------------------------------- pre-submission review (2026-12-08)
def two_users(caps, demands):
    return star(2.0, caps, demands)


@pytest.mark.parametrize("caps,demands,lam,Sstar", [
    ([1e-11, 0.9], [1e-10, 1.0], 0.1, [True, False]),      # former result 0.9 (!)
    ([0.5, 0.5 + 2e-10], [1.0, 1.0], 0.5, [True, False]),  # near tie
    ([0.5, 0.5], [1.0, 1.0], 0.5, [True, True]),           # exact tie
])
def test_review_counterexamples(caps, demands, lam, Sstar):
    dk = dinkelbach_mincut(two_users(caps, demands), 1.0)
    assert dk["lam"] == pytest.approx(lam, rel=1e-12)
    assert dk["S"].tolist() == Sstar and dk["certified"]


def test_demands_spanning_many_orders():
    """Demands log-uniform over 10 orders of magnitude: Algorithm 1 = exhaustive
    minimum, its S* = union of the exhaustive minimisers, at most |J| max-flows."""
    rng = random.Random(11)
    n_cases = 0
    for _ in range(80):
        net = random_tree(rng.randint(4, 12), rng, head=True, dt=0.05)
        if not 2 <= net.J <= 9:
            continue
        n_cases += 1
        D = np.array([10 ** rng.uniform(-8, 2) for _ in range(net.J)])
        net = net.copy_with(D=D)
        S = all_subsets(net.J)
        T = float(net.tau.max()) + 1.0
        ratios = (T * rank_f(net, S) - kappa(net, S)) / (S @ net.Dhat)
        lb = ratios.min()
        dk = dinkelbach_mincut(net, T)
        assert dk["certified"] and dk["iters"] <= net.J
        assert dk["upper"] - dk["lower"] <= 1e-12
        lstar = min(1.0, lb)
        assert dk["lower"] <= lstar * (1 + 1e-12) and dk["upper"] >= lstar * (1 - 1e-12)
        if lb < 1:
            assert dk["set_verified"]
            assert dk["ratio"] == pytest.approx(lb, rel=1e-9)
            Sx = S[ratios <= lb * (1 + 1e-9)].any(axis=0)
            assert dk["S"].tolist() == Sx.tolist()
    assert n_cases >= 40


# ------------------------------------- second re-review (rev2): interval certificate
def test_absolute_floor_counterexample():
    """D = (1e-14, 1), leaf capacities (1e-15, 0.9): v1.2.0 returned 0.9 with
    certified=True; the interval certificate must give 0.1 and S* = {1}."""
    dk = dinkelbach_mincut(two_users([1e-15, 0.9], [1e-14, 1.0]), 1.0)
    assert dk["certified"]
    assert dk["lower"] <= 0.1 * (1 + 1e-12) and dk["upper"] >= 0.1 * (1 - 1e-12)
    assert dk["upper"] - dk["lower"] <= 1e-12
    assert dk["lam"] == pytest.approx(0.1, rel=1e-12)
    assert dk["S"].tolist() == [True, False]


@pytest.mark.parametrize("d", [1e-16, 1e-14, 1e-12, 1e-9, 1e-6])
def test_tiny_demand_with_tiny_capacity(d):
    dk = dinkelbach_mincut(two_users([0.1 * d, 0.9], [d, 1.0]), 1.0)
    assert dk["certified"] and dk["upper"] - dk["lower"] <= 1e-12
    assert dk["lower"] <= 0.1 * (1 + 1e-12) <= dk["upper"] * (1 + 2e-12)
    assert dk["S"].tolist() == [True, False]


def test_near_tie_below_resolution_gives_eps_bottleneck_set():
    """c = (0.5, 0.5 + 1e-14): exact S* = {1}.  Below the requested resolution the
    returned set is only an eps-bottleneck set (it contains S* and its ratio is within
    eps of lambda*); exact membership is not claimed."""
    net = two_users([0.5, 0.5 + 1e-14], [1.0, 1.0])
    dk = dinkelbach_mincut(net, 1.0)
    assert dk["certified"] and dk["lower"] <= 0.5 <= dk["upper"]
    assert dk["upper"] - dk["lower"] <= 1e-12
    assert dk["S"][0]
    ratio_S = phi_T(net, 1.0, dk["S"]) / net.Dhat[dk["S"]].sum()
    assert ratio_S <= dk["lower"] + 1e-12


def test_unverified_lp_fallback_is_not_certified(monkeypatch):
    """If max-flow makes no progress and the LP returns an infeasible point (as some
    solvers did on the rev2 counterexample: value 0.9, capacity exceeded 9 times), the
    result must not be certified and `lam` must be the lower end.  The LP schedule is
    scaled down until every capacity holds, so it can only give a valid lower bound."""
    import delayfair.theorem1 as t1
    net = two_users([1e-15, 0.9], [1e-14, 1.0])
    real = t1._max_flow

    def stuck(net_, T_, lam_, rtol=t1.RTOL_FLOW):
        r = real(net_, T_, lam_, rtol)
        r["S"] = np.ones(net_.J, dtype=bool)
        r["sat"] = np.full(net_.J, 0.0)
        return r

    def bad_lp(net_, T_, **kw):
        good = real_lp(net_, T_)
        return dict(good, lam=0.9, rates=good["rates"] * 9.0, y=good["y"] * 9.0)
    real_lp = t1.solve_lp
    monkeypatch.setattr(t1, "_max_flow", stuck)
    monkeypatch.setattr(t1, "solve_lp", bad_lp)
    dk = t1.dinkelbach_mincut(net, 1.0)
    assert not dk["certified"] and dk["lam"] == dk["lower"] <= 0.1
    assert not dk["set_verified"]          # J (ratio 0.9) is not an eps-bottleneck set


# ------------------------------------------ third re-review (rev3): time windows, bounds
def one_user(cap, demand, delay):
    return Network(parent={"r": None, "a": "r"}, cap={"a": cap}, eta={"a": 1.0},
                   tau={"a": delay}, user_node={"a": "a"}, demand={"a": demand})


@pytest.mark.parametrize("scale", [1.0, 2.0 ** 30])
def test_short_positive_window_is_kept(scale):
    """T = 1, tau = 1 - 2^-31, c = 1, D = 2^-30: lambda* = 1/2 exactly.  v1.2.1 dropped
    the window (time tolerance 1e-9) and returned a certified 0; the result must not
    depend on the unit of time."""
    net = one_user(1.0 / scale, 2.0 ** -30, (1.0 - 2.0 ** -31) * scale)
    T = scale
    dk = dinkelbach_mincut(net, T)
    assert dk["certified"] and dk["lower"] <= 0.5 <= dk["upper"]
    assert dk["upper"] - dk["lower"] <= 1e-12
    assert solve_lp(net, T)["lam"] == pytest.approx(0.5, rel=1e-9)


def test_empty_window_gives_zero():
    net = one_user(1.0, 1.0, 1.0)
    dk = dinkelbach_mincut(net, 1.0)
    assert dk["lam"] == 0.0 and dk["S"].tolist() == [True] and dk["set_verified"]
    assert dinkelbach_mincut(net, 1.0 + 2.0 ** -40)["lam"] > 0.0


def test_schedule_lower_bound_has_no_feasibility_tolerance():
    """A schedule exceeding a capacity by a relative 5e-10 (constructed probe) must not
    give a lower bound above the true maximum 0.5."""
    from delayfair.theorem1 import _schedule_lower, layers
    net = two_users([0.5, 0.5], [1.0, 1.0])
    _, ell, _ = layers(net, 1.0)
    y = np.array([[0.5 * (1 + 5e-10)], [0.5]]) * ell
    assert _schedule_lower(net, 1.0, y) <= 0.5


def test_interval_ordered_on_random_trees():
    rng = random.Random(5)
    k = 0
    while k < 150:
        net = random_tree(rng.randint(4, 14), rng, head=True, dt=0.05)
        if not 2 <= net.J <= 10 or net.tau.max() >= 9.9:
            continue
        dk = dinkelbach_mincut(net, 10.0)
        lp = solve_lp(net, 10.0)["lam"]
        assert dk["certified"] and dk["lower"] <= dk["upper"]
        assert dk["lower"] <= lp * (1 + 1e-12) and lp <= dk["upper"] * (1 + 1e-12)
        k += 1


# ---------------------------- independent review 2: small terms in the laminar rank
def test_many_tiny_terminals_on_a_chain():
    """2000 terminals with demand = capacity = 1e-16 hanging off a chain of shared
    edges (capacity 2) and one unit user at the end: lambda* = 1.  Floating-point
    summation lost the tiny terms and gave an interval below 1; the upper end is now
    evaluated in exact rational arithmetic."""
    n = 2000
    parent, cap, dem = {"r": None}, {}, {}
    prev = "r"
    for i in range(n):
        v = f"c{i}"
        parent[v], cap[v] = prev, 2.0
        prev = v
        parent[f"t{i}"], cap[f"t{i}"], dem[f"t{i}"] = v, 1e-16, 1e-16
    parent["big"], cap["big"], dem["big"] = prev, 1.0, 1.0
    one = {k: 1.0 for k in cap}
    zero = {k: 0.0 for k in cap}
    net = Network(parent, cap, one, zero, {k: k for k in dem}, dem)
    dk = dinkelbach_mincut(net, 1.0)
    assert dk["certified"] and dk["lower"] <= 1.0 <= dk["upper"]
    assert dk["lam"] == 1.0


def test_infinite_terminal_capacity_exact_ratio():
    """Terminal capacities may be infinite; the exact set ratio keeps them as an
    exact symbol (min with a finite ancestor), so no floating-point fallback occurs."""
    from fractions import Fraction
    from delayfair.theorem1 import _phi_exact, _ratio
    net = star(1.0, [math.inf, math.inf, 0.1], [1.0, 2.0, 0.1])
    S = np.ones(3, dtype=bool)
    assert _phi_exact(net, 1.0, S) == Fraction(1)
    assert _ratio(net, 1.0, S) == float(Fraction(1) / (Fraction(3) + Fraction(0.1)))
    dk = dinkelbach_mincut(net, 1.0)
    lp = solve_lp(net, 1.0)
    assert dk["certified"] and dk["lower"] <= lp["lam"] <= dk["upper"]
    # an unbounded path to the root gives an infinite ratio
    net2 = star(math.inf, [math.inf, 1.0], [1.0, 1.0])
    assert _phi_exact(net2, 1.0, np.array([True, False])) == math.inf
    assert _ratio(net2, 1.0, np.array([True, False])) == math.inf


def test_near_static_tie_exact_kappa_bar_and_T0():
    """Third independent review: head 2, terminal capacities 1/2 and 1/2 + 1e-14,
    rates 1, delays 0 and 1.  Exactly, only the first terminal is statically tight,
    kappa_bar = 0 and T0 = 2251799813685293/45 (about 5e13) for the represented floats;
    a relative tie tolerance 1e-12 gave kappa_bar = 0.5 and T0 = 0."""
    from fractions import Fraction
    from delayfair import static_tight_edges, asymptotic_threshold
    net = star(2.0, [0.5, 0.5 + 1e-14], [1.0, 1.0], delays=[0.0, 1.0])
    L0, Estar, _ = static_tight_edges(net)
    assert L0 == 0.5 and len(Estar) == 1 and net.B[Estar[0]].tolist() == [True, False]
    kb, S, _ = kappa_bar(net)
    assert kb == 0.0
    assert asymptotic_threshold(net, exact=True) == Fraction(2251799813685293, 45)
    # the old tolerance-based answer, kept only for comparison
    assert kappa_bar(net, rtol=1e-12)[0] > 0.49


# ------------------------------------- fifth review (rev10): set check after closing
def shared_branch(shared, d=1e-10):
    """Head 2000; a branch of capacity `shared` to users A, B (terminal capacities
    infinite, demands d) and user C (capacity 1100, demand 1000); no losses, no delays."""
    parent = {"r": None, "h": "r", "ab": "h", "A": "ab", "B": "ab", "C": "h"}
    cap = {"h": 2000.0, "ab": shared, "A": math.inf, "B": math.inf, "C": 1100.0}
    one = {k: 1.0 for k in cap}
    zero = {k: 0.0 for k in cap}
    return Network(parent, cap, one, zero, {"A": "A", "B": "B", "C": "C"},
                   {"A": d, "B": d, "C": 1000.0})


@pytest.mark.parametrize("factor,lam_bar", [(1.0, 1.0), (1 - 4e-13, 0.9999999999996)])
def test_closed_interval_does_not_verify_set(factor, lam_bar):
    """Exactly lambda_bar = Phi_T({A,B})/Dhat({A,B}) = factor and S* = {A, B}, while
    Phi_T(J)/Dhat(J) = 1.1.  v1.2.6 closed the capped interval through the LP fallback
    and returned S = J with ratio 1.1 (the branch, 2d/U = 1e-13 in normalised units,
    is never residual).  The set is now checked separately; one more max-flow at
    lam_p = 1 finds and verifies {A, B}."""
    from delayfair.theorem1 import _ratio
    net = shared_branch(2e-10 * factor)
    dk = dinkelbach_mincut(net, 1.0)
    assert dk["certified"] and dk["set_verified"]
    assert dk["S"].tolist() == [True, True, False]
    assert dk["ratio"] == _ratio(net, 1.0, dk["S"]) == pytest.approx(lam_bar, rel=1e-15)
    assert dk["lower"] <= lam_bar <= dk["upper"] and dk["upper"] - dk["lower"] <= 1e-12
    assert dk["iters"] <= net.J
