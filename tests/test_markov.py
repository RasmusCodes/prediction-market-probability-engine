import numpy as np
import pytest

from pmpe.core.markov import MarkovChain, estimate_transition_matrix, matrix_power

P3 = np.array([[0.9, 0.08, 0.02], [0.15, 0.8, 0.05], [0.25, 0.25, 0.5]])


def test_matrix_power_and_stationary():
    assert np.allclose(matrix_power(P3, 37), np.linalg.matrix_power(P3, 37))
    mc = MarkovChain(P3)
    pi = mc.stationary()
    assert np.allclose(pi @ P3, pi)
    w, V = np.linalg.eig(P3.T)
    v = np.real(V[:, np.argmin(np.abs(w - 1))])
    assert np.allclose(pi, v / v.sum())
    pw, it = mc.stationary_power()
    assert np.allclose(pw, pi, atol=1e-10)
    assert mc.is_irreducible() and mc.period(0) == 1


def test_against_quantecon():
    qe = pytest.importorskip("quantecon")
    ref = qe.MarkovChain(P3).stationary_distributions[0]
    assert np.allclose(MarkovChain(P3).stationary(), ref, atol=1e-12)


def test_gamblers_ruin_absorption_known_answers():
    N = 6
    P = np.zeros((N + 1, N + 1))
    P[0, 0] = P[N, N] = 1.0
    for i in range(1, N):
        P[i, i - 1] = P[i, i + 1] = 0.5
    mc = MarkovChain(P)
    res = mc.absorbing_analysis([0, N])
    i = np.arange(1, N)
    assert np.allclose(res["B"][:, 1], i / N)           # P(reach N before 0) = i/N
    assert np.allclose(res["expected_steps"], i * (N - i))  # expected duration i(N - i)


def test_hitting_probability_matches_simulation_and_estimation():
    mc = MarkovChain(P3, ["expansion", "slowdown", "recession"])
    exact = mc.hitting_probability("expansion", "recession", within=8)
    rng = np.random.default_rng(0)
    hits = [np.any(mc.simulate("expansion", 8, rng)[1:] == 2) for _ in range(40000)]
    assert np.mean(hits) == pytest.approx(exact, abs=0.01)
    seq = mc.simulate(0, 200000, rng)
    est = estimate_transition_matrix([seq], 3)["P"]
    assert np.allclose(est, P3, atol=0.01)
