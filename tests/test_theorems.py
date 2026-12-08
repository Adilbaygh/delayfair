"""Unit tests of section 7.3 of the article plus the new statements (Theorems 1*, 2*)."""
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delayfair import (bounds, cut_bruteforce, dinkelbach_mincut, kappa, lambda_star,  # noqa
                       leximin, phi_T, rank_f, simulate, solve_lp, all_subsets)
from delayfair.generators import example_65, harmonic_example, random_tree  # noqa: E402


def _rand(seed, n=9, dt=None):
    rng = random.Random(seed)
    while True:
        net = random_tree(n, rng, dt=dt)
        if net.J >= 2 and net.tau.max() < 9:
            return net


def test_example_65():
    net = example_65()
    assert lambda_star(net, 2.0) == pytest.approx(8 / 9)
    assert cut_bruteforce(net, 2.0) == pytest.approx(8 / 9)
    b = bounds(net, 2.0)
    assert b["Lambda_low"] == pytest.approx(5 / 6)
    assert min(1, b["Lambda_up"]) == pytest.approx(1.0)


def test_zero_delay_equals_static():
    net = _rand(1)
    net0 = net.copy_with(tau_e=np.zeros(net.E))
    b = bounds(net0, 10.0)
    lam = lambda_star(net0, 10.0)
    assert lam == pytest.approx(min(1, b["Lambda0"]))
    assert b["Lambda_low"] == pytest.approx(b["Lambda0"])
    assert b["Lambda_up"] == pytest.approx(b["Lambda0"])


def test_equal_delays():
    """All tau_j equal to tau: lambda* = min{1, (1 - tau/T) Lambda0} and both bounds agree."""
    net = _rand(2)
    tau = 1.5
    te = np.zeros(net.E)
    te[net.user_edge] = tau  # only terminal edges delay -> every path delay = tau
    n2 = net.copy_with(tau_e=te)
    T = 10.0
    b = bounds(n2, T)
    assert lambda_star(n2, T) == pytest.approx(min(1, (1 - tau / T) * b["Lambda0"]))
    assert b["Lambda_low"] == pytest.approx(b["Lambda_up"])


def test_unreachable_user():
    net = _rand(3)
    assert lambda_star(net, net.tau.max()) == 0.0


@pytest.mark.parametrize("seed", range(8))
def test_lp_cut_mincut_decomposition(seed):
    net = _rand(100 + seed, n=11)
    T = 10.0
    lam = lambda_star(net, T)
    assert lam == pytest.approx(cut_bruteforce(net, T), abs=1e-9)
    dk = dinkelbach_mincut(net, T)
    assert lam == pytest.approx(dk["lam"], abs=1e-9)
    assert dk["iters"] <= net.J
    S = all_subsets(net.J)
    assert np.allclose(phi_T(net, T, S), T * rank_f(net, S) - kappa(net, S), atol=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_bounds_and_gap(seed):
    net = _rand(200 + seed, n=12)
    T = 10.0
    lam = lambda_star(net, T)
    b = bounds(net, T)
    assert min(1, b["Lambda_low"]) <= lam + 1e-9 <= min(1, b["Lambda_up"]) + 2e-9
    assert min(1, b["Lambda_up"]) <= b["rho"] * min(1, b["Lambda_low"]) + 1e-9
    assert b["rho"] <= b["rho_log"] + 1e-12 <= b["old_gap"] + 1e-12


def test_harmonic_tightness():
    for n in (2, 5, 9):
        net = harmonic_example(n)
        b = bounds(net, float(n))
        Hn = sum(1 / k for k in range(1, n + 1))
        assert b["rho"] == pytest.approx(Hn)
        assert lambda_star(net, float(n)) / b["Lambda_low"] == pytest.approx(Hn)


def test_simulation_and_leximin():
    net = _rand(7, n=10, dt=0.05)
    T = 10.0
    lp = solve_lp(net, T)
    sim = simulate(net, T, lp, 0.05)
    assert sim["max_cap_ratio"] <= 1 + 1e-9
    assert sim["sat"].min() >= lp["lam"] - 1e-9
    lev, rounds = leximin(net, T)
    assert lev.min() == pytest.approx(lp["lam"], abs=1e-7)
