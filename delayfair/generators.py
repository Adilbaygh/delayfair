"""Test instances: random trees, the example of section 6.5, harmonic tightness
example for the gap factor, and a synthetic network with the size of Gone Abat Jap.
"""
from __future__ import annotations

import csv
import os
import random

import numpy as np

from .network import Network


def random_tree(n_nodes, rng, head=True, tau_range=(0.0, 2.0), eta_range=(0.8, 1.0),
                cap_range=(0.5, 5.0), dem_range=(1.0, 30.0), dt=None):
    """Random rooted tree; node 0 = source, (if head) node 1 = end of the head edge.
    Users at all leaves. Delays summed along paths. If dt is given, edge delays are
    multiples of dt."""
    parent = {0: None}
    if head:
        parent[1] = 0
        for v in range(2, n_nodes):
            parent[v] = rng.randrange(1, v)
    else:
        for v in range(1, n_nodes):
            parent[v] = rng.randrange(0, v)
    has_child = {p for p in parent.values() if p is not None}
    leaves = [v for v in parent if v != 0 and v not in has_child]
    cap = {v: rng.uniform(*cap_range) for v in parent if v != 0}
    eta = {v: rng.uniform(*eta_range) for v in parent if v != 0}
    tau = {}
    for v in parent:
        if v == 0:
            continue
        t = rng.uniform(*tau_range)
        if dt:
            t = round(t / dt) * dt
        tau[v] = t
    users = {f"u{v}": v for v in leaves}
    dem = {f"u{v}": rng.uniform(*dem_range) for v in leaves}
    return Network(parent, cap, eta, tau, users, dem, name=f"rand{n_nodes}")


def example_65():
    """Section 6.5: head chat=10, two terminal edges chat=6; theta_b=1, Dhat_b=6;
    theta_a=2, Dhat_a=12 (we take T=2, tau_a=0, tau_b=1)."""
    parent = {"r": None, "x": "r", "a": "x", "b": "x"}
    cap = {"x": 10.0, "a": 6.0, "b": 6.0}
    eta = {"x": 1.0, "a": 1.0, "b": 1.0}
    tau = {"x": 0.0, "a": 0.0, "b": 1.0}
    return Network(parent, cap, eta, tau, {"a": "a", "b": "b"}, {"a": 12.0, "b": 6.0},
                   name="ex6.5")


def harmonic_example(n, T=None):
    """One bottleneck edge with chat = 1 shared by n users (uncapacitated terminal
    edges) with deadlines theta_k = k and Dhat_k = 2.  Then lambda* = Lambda_up = 1/2,
    Lambda_low = 1/(2 H_n) and rho = H_n: the gap bound of Theorem 2* is attained."""
    T = float(n) if T is None else T
    parent = {"r": None, "h": "r"}
    cap, eta, tau = {"h": 1.0}, {"h": 1.0}, {"h": 0.0}
    users, dem = {}, {}
    for k in range(1, n + 1):
        leaf = f"l{k}"
        parent[leaf] = "h"
        cap[leaf], eta[leaf], tau[leaf] = np.inf, 1.0, T - k  # theta_k = k
        users[f"u{k}"] = leaf
        dem[f"u{k}"] = 2.0
    return Network(parent, cap, eta, tau, users, dem, name=f"harm{n}")


# ------------------------------------------------------------------ synthetic GAJ
def synthetic_gaj(path_dir, seed=2026, n_nodes=36, n_leaves=20, period_days=10.0,
                  target_L0=0.85):
    """Write edges.csv / users.csv of a SYNTHETIC tree of the size of Gone Abat Jap
    (36 nodes, 35 edges, 20 terminals). Hydraulic parameters are plausible design
    values, NOT measurements; they only stand in until the real data are available."""
    rng = random.Random(seed)
    while True:
        parent = {0: None, 1: 0}
        for v in range(2, n_nodes):
            # attach preferentially to recent nodes -> elongated canal-like trees
            lo = max(1, v - 6)
            parent[v] = rng.randrange(lo, v)
        kids = {}
        for v, p in parent.items():
            if p is not None:
                kids.setdefault(p, []).append(v)
        leaves = [v for v in parent if v != 0 and v not in kids]
        depth = {0: 0}
        for v in range(1, n_nodes):
            depth[v] = depth[parent[v]] + 1
        if len(leaves) == n_leaves and max(kids.get(v, []).__len__() for v in parent) <= 3:
            break
    below = {v: [] for v in parent}
    for leaf in leaves:
        x = leaf
        while x != 0:
            below[x].append(leaf)
            x = parent[x]
    q_user = {leaf: rng.uniform(0.15, 0.8) for leaf in leaves}      # design flow, m3/s
    rows = []
    for v in range(1, n_nodes):
        qd = sum(q_user[l] for l in below[v])
        # outlets have spare capacity; the scarcity sits at the source / main canal
        if v in leaves:
            factor = rng.uniform(1.6, 2.2)
        elif v == 1:
            factor = 0.70
        else:
            factor = rng.uniform(0.8, 1.05)
        c = round(qd * factor, 3)
        main = depth[v] <= 3
        l = round(rng.uniform(2000, 7000) if main else rng.uniform(400, 3500), -1)
        h = round(0.35 + 0.55 * c ** 0.4, 2)
        vel = round(0.35 + 0.25 * c ** 0.3, 2)
        eta = round(float(np.exp(-rng.uniform(0.004, 0.012) * l / 1000)), 4)
        rows.append({"edge_id": f"e{v}", "parent_node": f"n{parent[v]}",
                     "child_node": f"n{v}", "l_m": l, "v_ms": vel, "h_m": h,
                     "c_m3s": c, "eta": eta, "source": "synthetic"})
    os.makedirs(path_dir, exist_ok=True)
    with open(os.path.join(path_dir, "edges.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # demands: proportional to design flow * period, scaled to the target Lambda0
    users = [{"user_id": f"U{i+1:02d}", "node": f"n{leaf}",
              "D_m3": q_user[leaf] * 86400 * period_days * rng.uniform(0.9, 1.3)}
             for i, leaf in enumerate(sorted(leaves))]
    tmp_users = os.path.join(path_dir, "users.csv")
    with open(tmp_users, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["user_id", "node", "D_m3"])
        w.writeheader()
        w.writerows(users)
    net = Network.from_csv(os.path.join(path_dir, "edges.csv"), tmp_users)
    DJ = net.B @ net.Dhat
    L0 = np.min(net.chat * period_days / DJ)
    scale = L0 / target_L0
    for u in users:
        u["D_m3"] = round(u["D_m3"] * scale, -1)
    with open(tmp_users, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["user_id", "node", "D_m3"])
        w.writeheader()
        w.writerows(users)


# ------------------------------------------------------------------ representative GAJ
def _manning_depth(Q, b, m=1.5, n=0.025, S=2e-4):
    """Normal depth h (m) and mean velocity v (m/s) of a trapezoidal earthen channel."""
    lo, hi = 1e-3, 10.0
    for _ in range(80):
        h = 0.5 * (lo + hi)
        A = (b + m * h) * h
        P = b + 2 * h * np.sqrt(1 + m * m)
        q = A * (A / P) ** (2 / 3) * np.sqrt(S) / n
        if q > Q:
            hi = h
        else:
            lo = h
    return h, Q / ((b + m * h) * h)


def representative_gaj(path_dir, seed=2027, supply_ratio=0.78, decade_m3_per_ha=950.0,
                       outlet_hydromodule=1.1):
    """REPRESENTATIVE (model) data for the Gone Abat Jap inter-farm network: 36 nodes,
    35 edges, 20 outlets.  Not measured.  Basis of every value (column `source`):
      topology   main canal of 7 reaches (1.5-4 km) + 4 distributaries (R1-R4)
      areas      20 water users, 250-1200 ha (total ~12-13 thousand ha)
      demand     peak decade (July, cotton): net ~67 mm -> ~950 m3/ha at the outlet
                 (on-farm efficiency ~0.71)
      capacity   outlets: 1.1 l/s/ha; canals: sum of downstream design flows x 0.85-1.0
                 (rotation); head edge = available supply = supply_ratio x peak need
      section    trapezoidal earthen, m = 1.5, n = 0.025, slope 2e-4; b from Q;
                 h, v from Manning at design flow
      losses     main canal 1 %/km, distributaries 1.5 %/km, outlets 2 %/km
                 (path efficiency ~0.8-0.95, cf. inter-farm 0.84, main 0.90)
    """
    rng = random.Random(seed)
    edges = []  # (child, parent, length_m, kind)
    main = ["m1", "m2", "m3", "m4", "m5", "m6", "m7"]
    prev = "src"
    for k, v in enumerate(main):
        edges.append((v, prev, rng.uniform(1500, 4000) if k else 800.0, "main"))
        prev = v
    dist = {"R1": ("m2", 2), "R2": ("m4", 3), "R3": ("m6", 2), "R4": ("m7", 1)}
    for name, (at, nseg) in dist.items():
        prev = at
        for s in range(nseg):
            v = f"{name.lower()}{s + 1}"
            edges.append((v, prev, rng.uniform(1500, 3500), "dist"))
            prev = v
    outlets_at = {"m1": 1, "m3": 1, "m5": 1, "m7": 1, "r11": 2, "r12": 2,
                  "r21": 2, "r22": 2, "r23": 2, "r31": 2, "r32": 2, "r41": 2}
    users = []
    k = 0
    for at, cnt in outlets_at.items():
        for _ in range(cnt):
            k += 1
            v = f"o{k:02d}"
            edges.append((v, at, rng.uniform(200, 1000), "outlet"))
            area = round(rng.uniform(250, 1200), -1)
            users.append((f"WUA{k:02d}", v, area))
    parent = {c: p for c, p, _, _ in edges}
    below = {c: [] for c, _, _, _ in edges}
    area_of = {v: a for _, v, a in users}
    for _, v, _ in users:
        x = v
        while x != "src":
            below[x].append(v)
            x = parent[x]
    total_need = sum(a * outlet_hydromodule / 1000 for _, _, a in users)   # m3/s
    rows = []
    loss = {"main": 0.010, "dist": 0.015, "outlet": 0.020}
    for c, p, L, kind in edges:
        qd = sum(area_of[o] * outlet_hydromodule / 1000 for o in below[c])
        if kind == "outlet":
            cap = qd
        elif c == "m1":
            cap = supply_ratio * total_need
        else:
            cap = qd * rng.uniform(0.85, 1.0)
        b = max(0.6, round(1.2 * np.sqrt(cap), 1))
        h, vel = _manning_depth(cap, b)
        eta = float(np.exp(-loss[kind] * L / 1000))
        rows.append({"edge_id": f"e_{c}", "parent_node": p, "child_node": c,
                     "l_m": round(L, -1), "v_ms": round(vel, 3), "h_m": round(h, 3),
                     "c_m3s": round(cap, 3), "eta": round(eta, 4),
                     "b_m": b, "m_side": 1.5, "n_manning": 0.025, "S0": 2e-4,
                     "source": f"representative ({kind}); Manning b={b} m, m=1.5, n=0.025, S=2e-4"})
    os.makedirs(path_dir, exist_ok=True)
    with open(os.path.join(path_dir, "edges.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(path_dir, "users.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["user_id", "node", "D_m3", "area_ha", "source"])
        w.writeheader()
        for u, v, a in users:
            w.writerow({"user_id": u, "node": v, "D_m3": round(a * decade_m3_per_ha, -1),
                        "area_ha": a, "source": "representative: peak decade ~67 mm net, on-farm eff. 0.71"})
