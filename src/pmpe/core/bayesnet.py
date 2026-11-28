"""Discrete Bayesian networks from scratch.

A Bayesian network is a directed acyclic graph whose nodes are random variables, with one conditional probability
table (CPT) per node, P(X | parents(X)). The joint distribution factorises as

    P(X_1, ..., X_n) = prod_i P(X_i | parents(X_i)).

That factorisation is what makes evidence handling tractable and what encodes which pieces of evidence are
dependent: two pieces of evidence that share a parent (a common cause) are correlated, and conditioning on that
parent makes them independent. d-separation reads such independencies off the graph.

Inference
    Enumeration: build the full joint, sum out everything except the query, condition on the evidence. Exact,
        exponential in the number of variables; kept as the reference.
    Variable elimination (VE): multiply only the factors that mention a variable, sum it out, repeat. The cost is
        exponential only in the size of the largest intermediate factor, which the elimination order controls
        (greedy min-size order here). ``trace=True`` records every intermediate factor for the visualiser.
    Likelihood weighting: forward-sample the non-evidence variables, fix the evidence, weight each sample by
        prod P(e | parents); a Monte Carlo estimate whose accuracy is summarised by the effective sample size
        (sum w)^2 / sum w^2.

Factor algebra
    A factor phi(X_1..X_m) is an m-dimensional array. product(phi, psi) aligns shared variables on the same axis and
    multiplies by broadcasting; marginalize sums an axis away; reduce slices an axis at an observed value.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Factor", "BayesianNetwork"]


@dataclass
class Factor:
    variables: list[str]
    cards: list[int]
    values: np.ndarray
    label: str = ""

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=float).reshape(self.cards if self.cards else ())

    def _expand(self, all_vars: list[str], all_cards: list[int]) -> np.ndarray:
        perm = [self.variables.index(v) for v in all_vars if v in self.variables]
        arr = np.transpose(self.values, perm) if perm else self.values
        shape = [c if v in self.variables else 1 for v, c in zip(all_vars, all_cards)]
        return arr.reshape(shape)

    def product(self, other: "Factor") -> "Factor":
        all_vars = list(self.variables) + [v for v in other.variables if v not in self.variables]
        cardmap = dict(zip(self.variables, self.cards)) | dict(zip(other.variables, other.cards))
        all_cards = [cardmap[v] for v in all_vars]
        vals = self._expand(all_vars, all_cards) * other._expand(all_vars, all_cards)
        return Factor(all_vars, all_cards, vals)

    def marginalize(self, var: str) -> "Factor":
        i = self.variables.index(var)
        return Factor([v for v in self.variables if v != var], [c for j, c in enumerate(self.cards) if j != i],
                      self.values.sum(axis=i))

    def reduce(self, evidence: dict[str, int]) -> "Factor":
        f = self
        for var, idx in evidence.items():
            if var in f.variables:
                i = f.variables.index(var)
                f = Factor([v for v in f.variables if v != var], [c for j, c in enumerate(f.cards) if j != i],
                           np.take(f.values, idx, axis=i))
        return f

    def normalize(self) -> "Factor":
        s = self.values.sum()
        return Factor(list(self.variables), list(self.cards), self.values / s)

    def to_dict(self) -> dict:
        return {"variables": self.variables, "cards": self.cards, "values": np.round(self.values, 12).tolist(),
                "label": self.label}


@dataclass
class _Node:
    name: str
    states: list[str]
    parents: list[str]
    cpt: np.ndarray  # shape (*parent_cards, card)


@dataclass
class BayesianNetwork:
    nodes: dict[str, _Node] = field(default_factory=dict)

    # ------------------------------------------------------------------ construction
    def add_node(self, name: str, states, parents=(), cpt=None) -> "BayesianNetwork":
        """``cpt[i_1, ..., i_m, s] = P(name = s | parent_1 = i_1, ..., parent_m = i_m)``."""
        states = list(states)
        parents = list(parents)
        for p in parents:
            if p not in self.nodes:
                raise ValueError(f"parent {p} must be added before {name}")
        shape = [len(self.nodes[p].states) for p in parents] + [len(states)]
        cpt = np.asarray(cpt, dtype=float).reshape(shape)
        if not np.allclose(cpt.sum(axis=-1), 1.0, atol=1e-9):
            raise ValueError(f"CPT of {name} does not sum to one over its states")
        self.nodes[name] = _Node(name, states, parents, cpt)
        return self

    def card(self, name: str) -> int:
        return len(self.nodes[name].states)

    def state_index(self, name: str, state) -> int:
        if isinstance(state, (int, np.integer)):
            return int(state)
        return self.nodes[name].states.index(state)

    def factor(self, name: str) -> Factor:
        n = self.nodes[name]
        return Factor(n.parents + [name], [self.card(p) for p in n.parents] + [len(n.states)], n.cpt,
                      label=f"P({name}|{','.join(n.parents)})" if n.parents else f"P({name})")

    def children(self, name: str) -> list[str]:
        return [n for n, node in self.nodes.items() if name in node.parents]

    def topological_order(self) -> list[str]:
        indeg = {n: len(node.parents) for n, node in self.nodes.items()}
        q = deque([n for n, d in indeg.items() if d == 0])
        order = []
        while q:
            n = q.popleft()
            order.append(n)
            for c in self.children(n):
                indeg[c] -= 1
                if indeg[c] == 0:
                    q.append(c)
        if len(order) != len(self.nodes):
            raise ValueError("graph has a cycle")
        return order

    def _evidence_idx(self, evidence: dict | None) -> dict[str, int]:
        return {k: self.state_index(k, v) for k, v in (evidence or {}).items()}

    # ------------------------------------------------------------------ exact inference
    def joint(self) -> Factor:
        f = None
        for n in self.topological_order():
            f = self.factor(n) if f is None else f.product(self.factor(n))
        return f

    def query_enumeration(self, query: list[str] | str, evidence: dict | None = None) -> Factor:
        query = [query] if isinstance(query, str) else list(query)
        f = self.joint().reduce(self._evidence_idx(evidence))
        for v in list(f.variables):
            if v not in query:
                f = f.marginalize(v)
        perm = [f.variables.index(q) for q in query]
        return Factor(query, [self.card(q) for q in query], np.transpose(f.values, perm)).normalize()

    def query_ve(self, query: list[str] | str, evidence: dict | None = None, trace: bool = False):
        """Variable elimination with a greedy min-size elimination order."""
        query = [query] if isinstance(query, str) else list(query)
        ev = self._evidence_idx(evidence)
        factors = [self.factor(n).reduce(ev) for n in self.nodes]
        steps = []
        hidden = [v for v in self.nodes if v not in query and v not in ev]
        while hidden:
            def cost(v):
                vs = set()
                for f in factors:
                    if v in f.variables:
                        vs |= set(f.variables)
                return int(np.prod([self.card(u) for u in vs])) if vs else 0
            v = min(hidden, key=cost)
            hidden.remove(v)
            involved = [f for f in factors if v in f.variables]
            if not involved:
                continue
            rest = [f for f in factors if v not in f.variables]
            prod = involved[0]
            for f in involved[1:]:
                prod = prod.product(f)
            new = prod.marginalize(v)
            new.label = f"tau_{v}({','.join(new.variables)})"
            if trace:
                steps.append({"eliminate": v, "multiplied": [f.label or ",".join(f.variables) for f in involved],
                              "product_size": int(prod.values.size), "new_factor": new.to_dict()})
            factors = rest + [new]
        result = factors[0]
        for f in factors[1:]:
            result = result.product(f)
        for v in list(result.variables):
            if v not in query:
                result = result.marginalize(v)
        perm = [result.variables.index(q) for q in query]
        out = Factor(query, [self.card(q) for q in query], np.transpose(result.values, perm))
        evidence_prob = float(out.values.sum())
        out = out.normalize()
        if trace:
            return out, steps, evidence_prob
        return out

    def marginal(self, name: str, evidence: dict | None = None) -> dict[str, float]:
        f = self.query_ve(name, evidence)
        return dict(zip(self.nodes[name].states, f.values.tolist()))

    # ------------------------------------------------------------------ sampling
    def forward_sample(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name in self.topological_order():
            node = self.nodes[name]
            if node.parents:
                probs = node.cpt[tuple(out[p] for p in node.parents)]
            else:
                probs = np.broadcast_to(node.cpt, (n, node.cpt.shape[-1]))
            cum = np.cumsum(probs, axis=-1)
            u = rng.random(n)[:, None]
            out[name] = np.minimum((u > cum).sum(axis=-1), node.cpt.shape[-1] - 1)
        return out

    def likelihood_weighting(self, query: str, evidence: dict, n: int, rng: np.random.Generator) -> dict:
        ev = self._evidence_idx(evidence)
        samples: dict[str, np.ndarray] = {}
        logw = np.zeros(n)
        for name in self.topological_order():
            node = self.nodes[name]
            if node.parents:
                probs = node.cpt[tuple(samples[p] for p in node.parents)]
            else:
                probs = np.broadcast_to(node.cpt, (n, node.cpt.shape[-1]))
            if name in ev:
                samples[name] = np.full(n, ev[name])
                logw += np.log(np.maximum(probs[np.arange(n), ev[name]], 1e-300))
            else:
                cum = np.cumsum(probs, axis=-1)
                u = rng.random(n)[:, None]
                samples[name] = np.minimum((u > cum).sum(axis=-1), node.cpt.shape[-1] - 1)
        w = np.exp(logw - logw.max())
        k = self.card(query)
        est = np.array([w[samples[query] == s].sum() for s in range(k)]) / w.sum()
        ess = float(w.sum() ** 2 / np.sum(w ** 2))
        return {"distribution": dict(zip(self.nodes[query].states, est.tolist())), "ess": ess, "n": n}

    # ------------------------------------------------------------------ graph structure
    def ancestors(self, names) -> set[str]:
        out: set[str] = set()
        stack = list(names)
        while stack:
            v = stack.pop()
            for p in self.nodes[v].parents:
                if p not in out:
                    out.add(p)
                    stack.append(p)
        return out

    def d_separated(self, x: str, y: str, given=()) -> bool:
        """Reachability ("Bayes-ball") test of Koller & Friedman, Algorithm 3.1."""
        Z = set(given)
        A = Z | self.ancestors(Z)
        visited = set()
        reachable = set()
        stack = [(x, "up")]
        while stack:
            v, d = stack.pop()
            if (v, d) in visited:
                continue
            visited.add((v, d))
            if v not in Z:
                reachable.add(v)
            if d == "up" and v not in Z:
                stack += [(p, "up") for p in self.nodes[v].parents]
                stack += [(c, "down") for c in self.children(v)]
            elif d == "down":
                if v not in Z:
                    stack += [(c, "down") for c in self.children(v)]
                if v in A:
                    stack += [(p, "up") for p in self.nodes[v].parents]
        return y not in reachable

    def markov_blanket(self, x: str) -> set[str]:
        mb = set(self.nodes[x].parents) | set(self.children(x))
        for c in self.children(x):
            mb |= set(self.nodes[c].parents)
        mb.discard(x)
        return mb

    # ------------------------------------------------------------------ serialisation (for the browser terminal)
    def to_dict(self) -> dict:
        return {"nodes": [{"name": n.name, "states": n.states, "parents": n.parents, "cpt": n.cpt.tolist()}
                          for n in (self.nodes[k] for k in self.topological_order())]}

    @classmethod
    def from_dict(cls, d: dict) -> "BayesianNetwork":
        bn = cls()
        for n in d["nodes"]:
            bn.add_node(n["name"], n["states"], n["parents"], n["cpt"])
        return bn
