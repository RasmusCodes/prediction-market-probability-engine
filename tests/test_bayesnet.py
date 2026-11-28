import numpy as np
import pytest

from pmpe.core.bayesnet import BayesianNetwork


def deal_network():
    """A small merger-approval network: regulator stance drives both a second request and the final outcome."""
    bn = BayesianNetwork()
    bn.add_node("hostile_regulator", ["no", "yes"], cpt=[0.7, 0.3])
    bn.add_node("second_request", ["no", "yes"], ["hostile_regulator"], [[0.8, 0.2], [0.25, 0.75]])
    bn.add_node("financing_ok", ["no", "yes"], cpt=[0.05, 0.95])
    bn.add_node("closes", ["no", "yes"], ["hostile_regulator", "financing_ok"],
                [[[0.9, 0.1], [0.05, 0.95]], [[0.97, 0.03], [0.55, 0.45]]])
    bn.add_node("spread_wide", ["no", "yes"], ["second_request"], [[0.7, 0.3], [0.2, 0.8]])
    return bn


def test_variable_elimination_equals_enumeration():
    bn = deal_network()
    for ev in [{}, {"second_request": "yes"}, {"second_request": "yes", "financing_ok": "yes"},
               {"spread_wide": "yes"}]:
        a = bn.query_ve("closes", ev).values
        b = bn.query_enumeration("closes", ev).values
        assert np.allclose(a, b, atol=1e-14)


def test_against_pgmpy():
    pgm = pytest.importorskip("pgmpy")
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    try:
        from pgmpy.models import DiscreteBayesianNetwork as PGMNet
    except ImportError:  # older pgmpy
        from pgmpy.models import BayesianNetwork as PGMNet
    bn = deal_network()
    model = PGMNet([(p, n) for n, node in bn.nodes.items() for p in node.parents])
    for name, node in bn.nodes.items():
        card = len(node.states)
        if node.parents:
            vals = np.moveaxis(node.cpt, -1, 0).reshape(card, -1)
            cpd = TabularCPD(name, card, vals, evidence=node.parents,
                             evidence_card=[len(bn.nodes[p].states) for p in node.parents])
        else:
            cpd = TabularCPD(name, card, node.cpt.reshape(card, 1))
        model.add_cpds(cpd)
    infer = VariableElimination(model)
    for ev in [{}, {"second_request": 1}, {"spread_wide": 1, "financing_ok": 1}]:
        ref = infer.query(["closes"], evidence=ev, show_progress=False).values
        ours = bn.query_ve("closes", ev).values
        assert np.allclose(ours, ref, atol=1e-12)
    _ = pgm


def test_d_separation_rules():
    bn = deal_network()
    # common cause: second_request and closes are dependent, independent given the regulator
    assert not bn.d_separated("second_request", "closes")
    assert bn.d_separated("second_request", "closes", ["hostile_regulator"])
    # collider: regulator and financing are independent, dependent once 'closes' is observed
    assert bn.d_separated("hostile_regulator", "financing_ok")
    assert not bn.d_separated("hostile_regulator", "financing_ok", ["closes"])
    # chain through second_request
    assert bn.d_separated("hostile_regulator", "spread_wide", ["second_request"])
    assert bn.markov_blanket("hostile_regulator") == {"second_request", "closes", "financing_ok"}


def test_collider_dependence_shows_up_numerically():
    bn = deal_network()
    base = bn.marginal("financing_ok", {"closes": "no"})["yes"]
    explained = bn.marginal("financing_ok", {"closes": "no", "hostile_regulator": "yes"})["yes"]
    assert explained > base  # a hostile regulator "explains away" the failure


def test_likelihood_weighting_converges_and_trace_records_steps():
    bn = deal_network()
    exact = bn.marginal("closes", {"spread_wide": "yes"})["yes"]
    lw = bn.likelihood_weighting("closes", {"spread_wide": "yes"}, 200_000, np.random.default_rng(0))
    assert lw["distribution"]["yes"] == pytest.approx(exact, abs=0.01)
    out, steps, pe = bn.query_ve("closes", {"spread_wide": "yes"}, trace=True)
    assert len(steps) >= 2 and 0 < pe < 1
    rt = BayesianNetwork.from_dict(bn.to_dict())
    assert np.allclose(rt.query_ve("closes").values, bn.query_ve("closes").values)
