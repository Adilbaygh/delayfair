"""Numerical verification of Theorems 1* and 2* on random trees.

Writes results/verification_trials.csv and results/verification_summary.csv.
Run:  python scripts/verify_random.py [n_trials]
"""
import os
import random
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from delayfair import (all_subsets, bounds, cut_bruteforce, dinkelbach_mincut,  # noqa: E402
                       full_satisfaction_bracket, kappa, kappa_bar, lambda_star, leximin,
                       phi_T, rank_f, simulate, solve_lp)
from delayfair.generators import random_tree  # noqa: E402

SEED = 20261208
DT = 0.05   # delays are multiples of DT so that the physical simulation is exact


def is_concave(x, y, tol=1e-8):
    """Concavity of piecewise data on an arbitrary grid via slopes."""
    s = np.diff(y) / np.diff(x)
    return bool(np.all(np.diff(s) <= tol * (1 + np.abs(s[1:]))))


def one_trial(net, T, rng, full=True):
    r = {"J": net.J, "E": net.E, "T": T}
    lp = solve_lp(net, T)
    lam = lp["lam"]
    r["lam"] = lam
    # ---- Theorem 1 (ii): brute-force cut
    S_all = all_subsets(net.J)
    t0 = time.perf_counter()
    cut = cut_bruteforce(net, T)
    r["t_cut"] = time.perf_counter() - t0
    r["err_lp_cut"] = abs(lam - cut)
    # ---- Theorem 1* (b): Phi_T = T f - kappa
    phi = phi_T(net, T, S_all)
    fS = rank_f(net, S_all)
    kS = kappa(net, S_all)
    r["err_decomp"] = float(np.max(np.abs(phi - (T * fS - kS))))
    r["err_decomp_ratio"] = abs(min(1, np.min((T * fS - kS) / (S_all @ net.Dhat))) - lam)
    tmin_S = np.array([net.tau[s].min() for s in S_all])
    tmax_S = np.array([net.tau[s].max() for s in S_all])
    r["viol_kappa_bounds"] = int(np.sum((kS < fS * tmin_S - 1e-9) | (kS > fS * tmax_S + 1e-9)))
    # ---- submodularity of Phi_T (random pairs)
    idx = {tuple(s): i for i, s in enumerate(S_all)}
    worst = 0.0
    for _ in range(200):
        a = np.array([rng.random() < 0.5 for _ in range(net.J)])
        b = np.array([rng.random() < 0.5 for _ in range(net.J)])
        def val(s):
            return 0.0 if not s.any() else phi[idx[tuple(s)]]
        worst = max(worst, val(a | b) + val(a & b) - val(a) - val(b))
    r["submod_viol"] = worst
    # ---- Theorem 1* (d): Dinkelbach / min-cut
    t0 = time.perf_counter()
    dk = dinkelbach_mincut(net, T)
    r["t_dink"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    solve_lp(net, T)
    r["t_lp"] = time.perf_counter() - t0
    r["err_lp_dink"] = abs(lam - dk["lam"])
    r["dink_iters"] = dk["iters"]
    r["dink_certified"] = int(dk["certified"])
    r["dink_set_verified"] = int(dk["set_verified"])
    r["dink_width"] = dk["upper"] - dk["lower"]
    r["dink_iters_ok"] = int(dk["iters"] <= net.J)
    r["chain_nested"] = int(all(a > b for a, b in zip(dk["chain"], dk["chain"][1:])))
    # ---- Theorem 2* (e): Lipschitz sensitivity to delay errors
    te2 = np.clip(net.tau_e * np.array([rng.uniform(0.6, 1.4) for _ in range(net.E)]), 0, None)
    net2 = net.copy_with(tau_e=te2)
    if net2.tau.max() < T - 1e-6:
        delta = float(np.max(np.abs(net2.tau - net.tau)))
        r1, r2 = dk["ratio"], dinkelbach_mincut(net2, T)["ratio"]
        that = max(net.tau.max(), net2.tau.max())
        r["sens_ratio"] = abs(r1 - r2) / (delta * min(r1, r2) / (T - that)) if delta > 0 else 0.0
        r["viol_sens"] = int(abs(r1 - r2) > delta * min(r1, r2) / (T - that) * (1 + 1e-9) + 1e-14)
    # ---- Theorem 2 / 2*
    b = bounds(net, T)
    L0, Llow, Lup, rho = b["Lambda0"], b["Lambda_low"], b["Lambda_up"], b["rho"]
    r.update({"Lambda0": L0, "Lambda_low": Llow, "Lambda_up": Lup, "rho": rho,
              "rho_log": b["rho_log"], "old_gap": b["old_gap"]})
    r["viol_sandwich"] = int(not (min(1, Llow) <= lam + 1e-8 and lam <= min(1, Lup) + 1e-8))
    r["viol_L0_low"] = int((1 - b["tau_max"] / T) * L0 > Llow + 1e-9)
    r["viol_L0_up"] = int(Lup > (1 - b["tau_star"] / T) * L0 + 1e-9)
    r["viol_gap"] = int(min(1, Lup) > rho * min(1, Llow) + 1e-9)
    r["viol_rho_log"] = int(rho > b["rho_log"] + 1e-12)
    r["gap_ratio"] = lam / min(1, Llow) if Llow > 0 else np.nan
    # Corollary 2 (terminal edge attains Lambda_low)
    r["cor2_case"] = int(net.terminal[b["argmin_low"]])
    r["cor2_err"] = abs(lam - min(1, Llow)) if r["cor2_case"] else 0.0
    # ---- maximal bottleneck set == first leximin level
    if full and lam < 1 - 1e-7:
        lev, rounds = leximin(net, T)
        first = np.zeros(net.J, bool)
        first[rounds[0][1]] = True
        r["lex_match"] = int(np.array_equal(first, dk["S"]))
        r["lex_min_level_err"] = abs(lev.min() - lam)
        r["lex_compared"] = 1
    else:
        r["lex_match"] = np.nan          # lambda* = 1: no bottleneck to compare
        r["lex_min_level_err"] = 0.0
        r["lex_compared"] = 0
    # ---- physical-time simulation (Lemma 1)
    sim = simulate(net, T, lp, DT)
    r["sim_cap_ratio"] = sim["max_cap_ratio"]
    r["sim_sat_gap"] = float(np.min(sim["sat"]) - lam)
    # ---- replanning with frozen past (1b preview): lambda is preserved
    s0 = rng.uniform(0, net.theta(T).min())
    bnd, rates = lp["bounds"], lp["rates"]
    w = np.array([np.sum(rates[j] * np.clip(np.minimum(bnd[1:], s0) - bnd[:-1], 0, None))
                  for j in range(net.J)])
    lam2 = solve_lp(net, T, s0=s0, committed=w)["lam"]
    r["replan_err"] = abs(lam2 - lam)
    return r, S_all, fS, kS


def rate_checks(net, rng):
    """Fixed demand RATES d (net.D interpreted as rates): exact asymptotics."""
    out = {}
    net = net.copy_with(D=net.D / 10.0)   # rates equal to the volumes at T = 10
    tmax = net.tau.max()
    d = net.D.copy()
    Ts = tmax * np.array([1.05, 1.2, 1.5, 2, 3, 5, 8, 12, 20, 40, 80, 160])
    lam = np.array([lambda_star(net.copy_with(D=d * T), T) for T in Ts])
    dh = net.Dhat  # rates in source units
    DJ = net.B @ dh
    L0 = float(np.min(net.chat / DJ))
    out["L0_rate"] = L0
    x = 1 / Ts
    out["concave_in_x"] = int(is_concave(x[::-1], lam[::-1]))
    if L0 <= 1:
        TD = Ts * (L0 - lam)
        out["TDelta_nonincr"] = int(np.all(np.diff(TD) <= 1e-7 * (1 + TD[:-1])))
        kb, S, _ = kappa_bar(net)
        out["kappa_bar"] = kb
        # brute-force definition
        S_all = all_subsets(net.J)
        fS = rank_f(net, S_all)
        kS = kappa(net, S_all)
        dS = S_all @ dh
        mask = np.abs(fS / dS - L0) <= 1e-10 * max(1, L0)
        kb_brute = float(np.max(kS[mask] / dS[mask]))
        out["err_kappa_bar"] = abs(kb - kb_brute)
        b = bounds(net.copy_with(D=d * 10.0), 10.0)
        out["viol_kbar_range"] = int(not (b["tau_star"] * L0 - 1e-9 <= kb <= tmax * L0 + 1e-9))
        out["viol_Delta_ge_kbar"] = int(np.any(L0 - lam < kb / Ts - 1e-8))
        out["err_TDelta_limit"] = abs(TD[-1] - kb)
    else:
        # no scarcity: lambda*(T) = 1  iff  T >= T1 = max_S kappa(S)/(f(S) - dhat(S))
        S_all = all_subsets(net.J)
        fS, kS, dS = rank_f(net, S_all), kappa(net, S_all), S_all @ dh
        T1 = max(tmax, float(np.max(kS / (fS - dS))))
        ok_hi = lambda_star(net.copy_with(D=d * T1 * 1.001), T1 * 1.001) >= 1 - 1e-9
        ok_lo = True
        if T1 > tmax * 1.001:
            ok_lo = lambda_star(net.copy_with(D=d * T1 * 0.999), T1 * 0.999) < 1 - 1e-12
        out["T1"] = T1
        out["viol_T1"] = int(not (ok_hi and ok_lo))
        out["viol_T1_closed"] = int(T1 > tmax * L0 / (L0 - 1) + 1e-9)
    return out


def volume_checks(net):
    """Fixed VOLUMES: concavity of lambda*(T) and the minimal period T_full."""
    tmax = net.tau.max()
    lo, hi = full_satisfaction_bracket(net)
    Ts = np.linspace(tmax * 1.01, hi * 1.2, 25)
    lam = np.array([lambda_star(net, T) for T in Ts])
    out = {"concave_in_T": int(is_concave(Ts, lam)),
           "nondecr_in_T": int(np.all(np.diff(lam) >= -1e-9))}
    a, bb = max(lo, tmax) , hi
    for _ in range(60):
        mid = 0.5 * (a + bb)
        if lambda_star(net, mid) >= 1 - 1e-10:
            bb = mid
        else:
            a = mid
    Tfull = bb
    S_all = all_subsets(net.J)
    Tf_brute = float(np.max((S_all @ net.Dhat + kappa(net, S_all)) / rank_f(net, S_all)))
    Tf_brute = max(Tf_brute, tmax)
    out.update({"T_full": Tfull, "T_full_brute": Tf_brute,
                "err_T_full": abs(Tfull - Tf_brute) / Tf_brute,
                "viol_T_full_bracket": int(not (lo - 1e-7 <= Tfull <= hi + 1e-7))})
    return out


def main(n_trials=300):
    rng = random.Random(SEED)
    rows = []
    t_start = time.time()
    k = 0
    while k < n_trials:
        n = rng.randint(4, 17)
        net = random_tree(n, rng, head=True, dt=DT)
        if net.J > 11 or net.J < 2:
            continue
        T = 10.0
        if net.tau.max() >= T - DT:
            continue
        # rescale demands so that Lambda0(T) is spread over [0.3, 1.4] (incl. no scarcity)
        L0 = bounds(net, T)["Lambda0"]
        net = net.copy_with(D=net.D * L0 / rng.uniform(0.3, 1.4))
        r, *_ = one_trial(net, T, rng, full=True)
        r.update(rate_checks(net, rng))
        r.update(volume_checks(net))
        r["trial"] = k
        rows.append(r)
        k += 1
        if k % 50 == 0:
            print(f"  {k} trials, {time.time() - t_start:.0f}s")
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "verification_trials.csv"), index=False)

    def mx(c):
        return float(np.nanmax(df[c])) if c in df else np.nan

    def sm(c):
        return int(np.nansum(df[c])) if c in df else 0
    summ = [
        ("trials", len(df), ""),
        ("|J| range", f"{df.J.min()}-{df.J.max()}", ""),
        ("|E| range", f"{df.E.min()}-{df.E.max()}", ""),
        ("Th1(i)-(ii): max |LP - cut|", mx("err_lp_cut"), "LP = кесим"),
        ("Th1*(b): max |Phi_T - (T f - kappa)|", mx("err_decomp"), "декомпозиция"),
        ("Th1*(b): max |lambda* - min (Tf-kappa)/Dhat|", mx("err_decomp_ratio"), ""),
        ("Th1*(b): kappa bound violations", sm("viol_kappa_bounds"), ""),
        ("Th1*(a): max submodularity violation of Phi_T", mx("submod_viol"), "<=0 kerak"),
        ("Th1*(d): max |LP - Dinkelbach|", mx("err_lp_dink"), ""),
        ("Th1*(d): max max-flow calls (all counted)", int(df.dink_iters.max()), ""),
        ("Th1*(d): max-flow calls <= |J| (share)", float(df.dink_iters_ok.mean()), ""),
        ("Th1*(d): certified interval (share)", float(df.dink_certified.mean()), ""),
        ("Th1*(d): bottleneck set verified, lambda*<1 (count)",
         int(df.loc[df.lam < 1 - 1e-9, "dink_set_verified"].sum()),
         f"of {int((df.lam < 1 - 1e-9).sum())}"),
        ("Th1*(d): bottleneck set verified, all trials (count)",
         int(df.dink_set_verified.sum()), f"of {len(df)}"),
        ("Th1*(d): max certified interval width", mx("dink_width"), ""),
        ("Th1*(d): bottleneck chain strictly nested (share)", float(df.chain_nested.mean()), ""),
        ("Th1*(d): max bottleneck set == 1st leximin level (share)", float(np.nanmean(df.lex_match)), ""),
        ("Th1*(d): leximin compared (cases with lambda*<1)", int(df.lex_compared.sum()), ""),
        ("Th2: sandwich violations", sm("viol_sandwich"), ""),
        ("Th2: (1-tmax/T)L0 <= Llow violations", sm("viol_L0_low"), ""),
        ("Th2: Lup <= (1-t*/T)L0 violations", sm("viol_L0_up"), ""),
        ("Th2*(b): gap Lup <= rho*Llow violations", sm("viol_gap"), ""),
        ("Th2*(b): rho <= 1+ln((T-tmin)/(T-tmax)) violations", sm("viol_rho_log"), ""),
        ("Th2*(b): max lambda*/Llow", mx("gap_ratio"), ""),
        ("Th2*(e): sensitivity bound violations", sm("viol_sens"), ""),
        ("Th2*(e): max |dratio| / bound (min form)", mx("sens_ratio"), "<=1"),
        ("Th2*(b): max rho", mx("rho"), ""),
        ("Cor2: terminal-edge cases", sm("cor2_case"), ""),
        ("Cor2: max error", mx("cor2_err"), ""),
        ("Lemma1 sim: max inflow/capacity", mx("sim_cap_ratio"), "<=1"),
        ("Lemma1 sim: min(sat) - lambda*", float(np.nanmin(df.sim_sat_gap)), ">=0"),
        ("Replanning (frozen past): max |lambda_new - lambda*|", mx("replan_err"), ""),
        ("Th2*(c) rates: lambda* concave in 1/T (share)", float(df.concave_in_x.mean()), ""),
        ("Th2*(c) rates: T*Delta nonincreasing (share)", float(np.nanmean(df.TDelta_nonincr)), ""),
        ("Th2*(c) rates: max |kappa_bar(tight edges) - kappa_bar(definition)|", mx("err_kappa_bar"), ""),
        ("Th2*(c) rates: kappa_bar range violations", sm("viol_kbar_range"), ""),
        ("Th2*(c) rates: Delta >= kappa_bar/T violations", sm("viol_Delta_ge_kbar"), ""),
        ("Th2*(c) rates: |T Delta(T) - kappa_bar| at T=160 tmax", mx("err_TDelta_limit"), ""),
        ("Th2*(c) rates, no scarcity: cases", int(df["T1"].notna().sum()) if "T1" in df else 0, ""),
        ("Th2*(c) rates: T1 exactness violations", sm("viol_T1"), ""),
        ("Th2*(c) rates: T1 <= tmax L0/(L0-1) violations", sm("viol_T1_closed"), ""),
        ("Th2*(d) volumes: lambda* concave in T (share)", float(df.concave_in_T.mean()), ""),
        ("Th2*(d) volumes: max rel |T_full(bisect) - T_full(formula)|", mx("err_T_full"), ""),
        ("Th2*(d) volumes: T_full bracket violations", sm("viol_T_full_bracket"), ""),
        ("mean time LP [ms]", 1e3 * float(df.t_lp.mean()), ""),
        ("mean time Dinkelbach [ms]", 1e3 * float(df.t_dink.mean()), ""),
        ("mean time brute cut [ms]", 1e3 * float(df.t_cut.mean()), ""),
    ]
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.3e}" if (v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e4)) else f"{v:.4g}"
        return str(v)
    summ = [(a, fmt(v), n) for a, v, n in summ]
    sdf = pd.DataFrame(summ, columns=["check", "value", "note"])
    sdf.to_csv(os.path.join(ROOT, "results", "verification_summary.csv"), index=False)
    with pd.option_context("display.max_colwidth", 80, "display.width", 160):
        print(sdf.to_string(index=False))
    print(f"total {time.time() - t_start:.0f}s, seed={SEED}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
