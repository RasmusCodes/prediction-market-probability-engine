"""Finite Markov chains.

A Markov chain on states {1..m} has P(X_{t+1} = j | X_t = i, past) = P_ij: the future depends on the past only
through the present. Rows of P sum to one.

n-step transitions   P(X_{t+n} = j | X_t = i) = (P^n)_ij  (Chapman-Kolmogorov). Distribution after n steps:
                     pi_n = pi_0 P^n. We compute P^n by repeated squaring: O(m^3 log n).
Stationary law       pi = pi P, sum pi = 1. Solve (P' - I) pi = 0 with one equation replaced by the normalisation.
                     Unique if the chain is irreducible; then the long-run fraction of time in state j is pi_j and
                     the mean return time to j is 1 / pi_j.
Absorbing chains     Order states as (transient, absorbing): P = [[Q, R], [0, I]]. The fundamental matrix
                     N = (I - Q)^{-1} = I + Q + Q^2 + ... counts expected visits to each transient state.
                     Absorption probabilities B = N R; expected steps to absorption t = N 1; their variance
                     (2N - I) t - t^2. Used for deal pipelines (announced -> review -> cleared/blocked).
Estimation           MLE of P_ij = n_ij / n_i from observed transitions; with a Dirichlet(alpha) prior per row the
                     posterior mean is (n_ij + alpha) / (n_i + m alpha), which keeps unseen transitions possible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["MarkovChain", "estimate_transition_matrix", "matrix_power"]


def matrix_power(P, n: int) -> np.ndarray:
    """P^n by repeated squaring (binary exponentiation)."""
    P = np.asarray(P, dtype=float)
    result = np.eye(P.shape[0])
    base = P.copy()
    while n > 0:
        if n & 1:
            result = result @ base
        base = base @ base
        n >>= 1
    return result


@dataclass
class MarkovChain:
    P: np.ndarray
    states: list[str] | None = None

    def __post_init__(self):
        self.P = np.asarray(self.P, dtype=float)
        if self.P.ndim != 2 or self.P.shape[0] != self.P.shape[1]:
            raise ValueError("P must be square")
        if np.any(self.P < -1e-12) or not np.allclose(self.P.sum(axis=1), 1.0, atol=1e-9):
            raise ValueError("rows of P must be probability vectors")
        if self.states is None:
            self.states = [str(i) for i in range(self.P.shape[0])]

    @property
    def m(self) -> int:
        return self.P.shape[0]

    def idx(self, s) -> int:
        return s if isinstance(s, (int, np.integer)) else self.states.index(s)

    def n_step(self, n: int) -> np.ndarray:
        return matrix_power(self.P, n)

    def distribution_after(self, pi0, n: int) -> np.ndarray:
        return np.asarray(pi0, dtype=float) @ self.n_step(n)

    def path_distributions(self, pi0, n: int) -> np.ndarray:
        """pi_0, pi_1, ..., pi_n stacked (for plotting how probability mass flows)."""
        out = [np.asarray(pi0, dtype=float)]
        for _ in range(n):
            out.append(out[-1] @ self.P)
        return np.vstack(out)

    def stationary(self) -> np.ndarray:
        A = self.P.T - np.eye(self.m)
        A[-1, :] = 1.0
        b = np.zeros(self.m)
        b[-1] = 1.0
        pi = np.linalg.solve(A, b)
        return np.clip(pi, 0.0, None) / np.clip(pi, 0.0, None).sum()

    def stationary_power(self, tol: float = 1e-13, max_iter: int = 100000) -> tuple[np.ndarray, int]:
        """Power iteration pi <- pi P from the uniform law (converges for irreducible aperiodic chains)."""
        pi = np.full(self.m, 1.0 / self.m)
        for it in range(1, max_iter + 1):
            new = pi @ self.P
            if np.max(np.abs(new - pi)) < tol:
                return new, it
            pi = new
        return pi, max_iter

    def communicating_classes(self) -> list[set[int]]:
        reach = (self.P > 0).astype(int) + np.eye(self.m, dtype=int)
        R = reach.copy()
        for _ in range(int(math.ceil(math.log2(max(self.m, 2)))) + 1):
            R = ((R @ R) > 0).astype(int)
        classes, seen = [], set()
        for i in range(self.m):
            if i in seen:
                continue
            cls = {j for j in range(self.m) if R[i, j] and R[j, i]}
            seen |= cls
            classes.append(cls)
        return classes

    def is_irreducible(self) -> bool:
        return len(self.communicating_classes()) == 1

    def period(self, state=0) -> int:
        """gcd of the lengths of return paths to ``state`` found by BFS levels (up to 2m steps)."""
        i = self.idx(state)
        g = 0
        reach = np.zeros(self.m)
        reach[i] = 1.0
        for n in range(1, 2 * self.m + 1):
            reach = reach @ (self.P > 0)
            reach = (reach > 0).astype(float)
            if reach[i] > 0:
                g = math.gcd(g, n)
        return g

    def absorbing_analysis(self, absorbing: list | None = None) -> dict:
        """Fundamental matrix, absorption probabilities and expected time to absorption."""
        if absorbing is None:
            absorbing = [i for i in range(self.m) if self.P[i, i] == 1.0]
        a_idx = [self.idx(s) for s in absorbing]
        t_idx = [i for i in range(self.m) if i not in a_idx]
        Q = self.P[np.ix_(t_idx, t_idx)]
        R = self.P[np.ix_(t_idx, a_idx)]
        N = np.linalg.inv(np.eye(len(t_idx)) - Q)
        B = N @ R
        t = N @ np.ones(len(t_idx))
        var_t = (2 * N - np.eye(len(t_idx))) @ t - t * t
        return {"transient": [self.states[i] for i in t_idx], "absorbing": [self.states[i] for i in a_idx],
                "N": N, "B": B, "expected_steps": t, "var_steps": var_t}

    def hitting_probability(self, start, target, within: int) -> float:
        """P(chain visits ``target`` at least once in steps 1..within), by making the target absorbing."""
        j = self.idx(target)
        P = self.P.copy()
        P[j, :] = 0.0
        P[j, j] = 1.0
        return float(matrix_power(P, within)[self.idx(start), j])

    def simulate(self, start, n_steps: int, rng: np.random.Generator) -> np.ndarray:
        x = np.empty(n_steps + 1, dtype=int)
        x[0] = self.idx(start)
        cum = np.cumsum(self.P, axis=1)
        u = rng.random(n_steps)
        for t in range(n_steps):
            x[t + 1] = min(int(np.searchsorted(cum[x[t]], u[t], side="right")), self.m - 1)
        return x


def estimate_transition_matrix(sequences, m: int, alpha: float = 0.0) -> dict:
    """Count transitions in one or more integer state sequences; posterior-mean estimate with Dirichlet(alpha)."""
    counts = np.zeros((m, m))
    for seq in sequences:
        seq = np.asarray(seq, dtype=int)
        np.add.at(counts, (seq[:-1], seq[1:]), 1.0)
    rows = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = (counts + alpha) / (rows + m * alpha)
    P = np.where(np.isfinite(P), P, 1.0 / m)
    return {"P": P, "counts": counts}
