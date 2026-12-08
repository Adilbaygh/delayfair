"""Single-source lossy capacitated canal tree with transport delays (assumptions A1-A6).

Edges are identified by their child node.  Internally edges get indices 0..E-1 in
BFS order (parents before children) and users get indices 0..J-1.

Reduced ("source-unit") quantities of section 6.2 of the article:
    pi_e     product of efficiencies of the edges strictly above e      (pi_{e0} = 1)
    H_j      product of efficiencies on the whole path root -> j
    sigma_e  delay from the root to the start of e
    tau_j    path delay root -> j
    chat_e = c_e / pi_e ,   Dhat_j = D_j / H_j ,   theta_j = T - tau_j
"""
from __future__ import annotations

import csv
from collections import deque

import numpy as np

G_ACC = 9.81


class Network:
    def __init__(self, parent, cap, eta, tau, user_node, demand, name="net"):
        """
        parent    : dict node -> parent node (exactly one root with parent None)
        cap, eta, tau : dict child_node -> capacity, efficiency, delay of the edge entering it
        user_node : dict user_id -> node at which the user takes water
        demand    : dict user_id -> net demand D_j (volume) for the period
        Users that sit at an internal node, or several users at one node, get a
        virtual leaf edge (cap = inf, eta = 1, tau = 0), as in the note to A1.
        """
        self.name = name
        parent = dict(parent)
        cap, eta, tau = dict(cap), dict(eta), dict(tau)
        roots = [v for v, p in parent.items() if p is None]
        if len(roots) != 1:
            raise ValueError(f"exactly one root required, got {roots}")
        self.root = roots[0]
        children = {v: [] for v in parent}
        for v, p in parent.items():
            if p is not None:
                if p not in parent:
                    raise ValueError(f"unknown parent {p} of {v}")
                children[p].append(v)
        # cycle / connectivity check
        seen, dq = {self.root}, deque([self.root])
        while dq:
            x = dq.popleft()
            for w in children[x]:
                if w in seen:
                    raise ValueError("cycle detected")
                seen.add(w)
                dq.append(w)
        if len(seen) != len(parent):
            raise ValueError("graph is not connected to the root")

        # virtual leaf edges for users not alone at a leaf
        at_node = {}
        for u, v in user_node.items():
            at_node.setdefault(v, []).append(u)
        user_leaf = {}
        for v, us in at_node.items():
            if v not in parent:
                raise ValueError(f"user node {v} not in tree")
            if v == self.root:
                raise ValueError("a user cannot sit at the root")
            if len(us) == 1 and not children[v]:
                user_leaf[us[0]] = v
            else:
                for u in us:
                    leaf = ("virt", u)
                    parent[leaf] = v
                    children[v].append(leaf)
                    children[leaf] = []
                    cap[leaf], eta[leaf], tau[leaf] = np.inf, 1.0, 0.0
                    user_leaf[u] = leaf
        leaves = [v for v in parent if v != self.root and not children[v]]
        bad = [v for v in leaves if v not in user_leaf.values()]
        if bad:
            raise ValueError(f"leaves without users: {bad[:5]}")

        # BFS order of edges
        order = []
        dq = deque(children[self.root])
        while dq:
            x = dq.popleft()
            order.append(x)
            dq.extend(children[x])
        self.edge_nodes = order
        eidx = {v: i for i, v in enumerate(order)}
        E = len(order)
        self.E = E
        self.edge_parent = np.array([eidx.get(parent[v], -1) for v in order])
        self.children_edges = [[eidx[w] for w in children[v]] for v in order]
        self.root_edges = [eidx[w] for w in children[self.root]]
        self.c = np.array([float(cap[v]) for v in order])
        self.eta = np.array([float(eta[v]) for v in order])
        self.tau_e = np.array([float(tau[v]) for v in order])
        if np.any(self.eta <= 0) or np.any(self.eta > 1):
            raise ValueError("efficiencies must lie in (0,1]")
        if np.any(self.c <= 0) or np.any(self.tau_e < 0):
            raise ValueError("capacities must be > 0 and delays >= 0")

        self.users = list(user_node.keys())
        J = len(self.users)
        self.J = J
        self.user_edge = np.array([eidx[user_leaf[u]] for u in self.users])
        self.D = np.array([float(demand[u]) for u in self.users])
        if np.any(self.D <= 0):
            raise ValueError("demands must be positive")

        self.pi = np.ones(E)
        self.sigma = np.zeros(E)
        for e in range(E):
            p = self.edge_parent[e]
            if p >= 0:
                self.pi[e] = self.pi[p] * self.eta[p]
                self.sigma[e] = self.sigma[p] + self.tau_e[p]
        # incidence B[e, j] = 1 iff j in J(e)
        self.B = np.zeros((E, J), dtype=bool)
        self.path = []
        for j in range(J):
            e = self.user_edge[j]
            p = []
            while e >= 0:
                self.B[e, j] = True
                p.append(e)
                e = self.edge_parent[e]
            self.path.append(p[::-1])
        te = self.user_edge
        self.H = self.pi[te] * self.eta[te]
        self.tau = self.sigma[te] + self.tau_e[te]
        self.chat = self.c / self.pi
        self.Dhat = self.D / self.H
        self.terminal = np.zeros(E, dtype=bool)
        self.terminal[te] = True
        self.post_order = list(range(E))[::-1]  # children before parents

    # ------------------------------------------------------------------ helpers
    def copy_with(self, D=None, tau_e=None, c=None):
        """Return a shallow copy with replaced demand / edge delays / capacities."""
        new = object.__new__(Network)
        new.__dict__.update(self.__dict__)
        if D is not None:
            new.D = np.asarray(D, float).copy()
        if tau_e is not None:
            new.tau_e = np.asarray(tau_e, float).copy()
            new.sigma = np.zeros(self.E)
            for e in range(self.E):
                p = self.edge_parent[e]
                if p >= 0:
                    new.sigma[e] = new.sigma[p] + new.tau_e[p]
            new.tau = new.sigma[self.user_edge] + new.tau_e[self.user_edge]
        if c is not None:
            new.c = np.asarray(c, float).copy()
            new.chat = new.c / new.pi
        new.Dhat = new.D / new.H
        return new

    def theta(self, T):
        return T - self.tau

    def summary(self):
        return (f"{self.name}: |E|={self.E}, |J|={self.J}, tau_max={self.tau.max():.4g}, "
                f"tau_min={self.tau.min():.4g}")

    # ------------------------------------------------------------------ I/O
    DELAY_KINDS = ("dynamic", "kinematic", "dynamic_wide", "kinematic_wide", "advective")

    @staticmethod
    def edge_delay(l, v, h, kind="dynamic", b=None, m=None):
        """Delay tau_e = l / celerity of the discharge response.

        dynamic         c = v + sqrt(g A/B)          (hydraulic depth A/B, trapezoid)
        kinematic       c = dQ/dA (Manning, trapezoid)
                          = v (5/3 - (2/3) A P' / (B P)),  P' = 2 sqrt(1 + m^2)
        dynamic_wide    c = v + sqrt(g h)            (wide-channel approximation)
        kinematic_wide  c = 5 v / 3                  (wide-channel approximation)
        advective       c = v                        (travel time of a water parcel)
        A = (b + m h) h, B = b + 2 m h, P = b + 2 h sqrt(1 + m^2).  The trapezoidal
        formulas need the bottom width b and the side slope m."""
        l, v, h = float(l), float(v), float(h)
        if kind in ("dynamic", "kinematic"):
            if b is None or m is None:
                raise ValueError(f"'{kind}' delays need the bottom width b and side slope m")
            A = (b + m * h) * h
            Bw = b + 2 * m * h
            P = b + 2 * h * np.sqrt(1 + m * m)
            if kind == "dynamic":
                c = v + np.sqrt(G_ACC * A / Bw)
            else:
                c = v * (5.0 / 3.0 - (2.0 / 3.0) * A * 2 * np.sqrt(1 + m * m) / (Bw * P))
        elif kind == "dynamic_wide":
            c = v + np.sqrt(G_ACC * h)
        elif kind == "kinematic_wide":
            c = 5.0 * v / 3.0
        elif kind == "advective":
            c = v
        else:
            raise ValueError(kind)
        return l / c

    @classmethod
    def from_csv(cls, edges_csv, users_csv, delay_kind="dynamic", time_unit=86400.0,
                 round_to=None, name=None):
        """edges.csv: edge_id,parent_node,child_node,l_m,v_ms,h_m,c_m3s,eta
                      [,b_m,m_side,n_manning,S0][,source]
        users.csv: user_id,node,D_m3
        Capacities are converted to volume per time unit (default m3/day), delays to
        the same time unit (see edge_delay for delay_kind); round_to (in time units)
        rounds every edge delay to a multiple of round_to (model time step)."""
        parent, cap, eta, tau = {}, {}, {}, {}
        with open(edges_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                p, ch = r["parent_node"], r["child_node"]
                parent.setdefault(p, None)
                parent[ch] = p
                b = float(r["b_m"]) if r.get("b_m") not in (None, "") else None
                m = float(r["m_side"]) if r.get("m_side") not in (None, "") else None
                t = float(cls.edge_delay(float(r["l_m"]), float(r["v_ms"]), float(r["h_m"]),
                                         delay_kind, b=b, m=m)) / time_unit
                if round_to:
                    t = round(t / round_to) * round_to
                tau[ch] = t
                cap[ch] = float(r["c_m3s"]) * time_unit
                eta[ch] = float(r["eta"])
        user_node, dem = {}, {}
        with open(users_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                user_node[r["user_id"]] = r["node"]
                dem[r["user_id"]] = float(r["D_m3"])
        return cls(parent, cap, eta, tau, user_node, dem,
                   name=name or str(edges_csv))
