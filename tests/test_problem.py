from __future__ import annotations

import numpy as np
import pytest
from helpers import above_matrix, gen_values, random_dag, ref_front_pairwise, ref_leq, safety_rules

from pogo import LexSelection, Metric, Poset, PosetalProblem, Relation, Selection


def _routes():
    return [
        {"name": "A", "risk": 0.1, "time": 30.0, "fuel": 3.0},
        {"name": "B", "risk": 0.1, "time": 25.0, "fuel": 9.0},
        {"name": "C", "risk": 0.5, "time": 10.0, "fuel": 1.0},
        {"name": "D", "risk": 0.1, "time": 25.0, "fuel": 4.0},
    ]


def _metrics():
    return [
        Metric("risk", lambda r: r["risk"], maximize=False),
        Metric("time", lambda r: r["time"], maximize=False),
        Metric("fuel", lambda r: r["fuel"], maximize=False),
    ]


def test_objects_minimize_and_front():
    # risk above both time and fuel; time and fuel incomparable
    poset = Poset(["risk", "time", "fuel"], [("time", "risk"), ("fuel", "risk")])
    prob = PosetalProblem(_routes(), _metrics(), poset)
    np.testing.assert_array_equal(prob.values, -prob.raw_values)
    front = prob.all_maximal()
    assert isinstance(front, Selection)
    # C loses on risk; among A, B, D: D beats B (same risk, time, less fuel); A vs D: incomparable
    assert [r["name"] for r in front] == ["A", "D"]
    assert front.indices.tolist() == [0, 3]
    one = prob.one_maximal()
    assert one.action["name"] in {"A", "D"} and one.index in (0, 3)
    lex = prob.all_lex_maximal()
    assert isinstance(lex, LexSelection)
    assert lex.indices.tolist() == [0, 3]
    for r in range(len(lex)):
        assert lex.witness_names(r)[0] == "risk"
    routes = prob.actions
    assert prob.compare(routes[3], routes[1]) is Relation.BETTER
    assert prob.compare(routes[1], routes[3]) is Relation.WORSE
    assert prob.compare(routes[0], routes[3]) is Relation.INCOMPARABLE
    assert prob.compare(routes[0], routes[0]) is Relation.EQUIVALENT
    assert prob.dominates(routes[0], routes[2]) and not prob.dominates(routes[2], routes[0])
    assert prob.leq(routes[1], routes[3]) and not prob.leq(routes[3], routes[1])
    assert prob.is_maximal(routes[0]) and not prob.is_maximal(routes[1])


def test_mapping_and_tuple_metric_specs_and_column_order():
    acts = [(1, 2), (2, 1), (0, 0)]
    a = PosetalProblem(acts, {"x": lambda a: a[0], "y": lambda a: a[1]}, Poset.chain(["y", "x"]))
    b = PosetalProblem(acts, [("x", lambda a: a[0]), ("y", lambda a: a[1], True)], [("x", "y")])
    assert a.all_maximal().actions == b.all_maximal().actions == [(1, 2)]
    assert a.metric_names == ("y", "x")  # poset column order
    assert b.metric_names == ("x", "y")  # relations: order of the metrics
    np.testing.assert_array_equal(a.values, [[2, 1], [1, 2], [0, 0]])


def test_from_matrix_fast_path_matches_objects():
    rng = np.random.default_rng(0)
    names, edges = random_dag(6, 0.3, rng)
    poset = Poset(names, edges)
    V = gen_values("quantized", 200, 6, rng)
    p1 = PosetalProblem.from_matrix(V, poset)
    p2 = PosetalProblem(list(range(200)), [Metric(n, lambda i, j=j: V[i, j]) for j, n in enumerate(names)], poset)
    assert p1.actions == list(range(200))
    for meth in ("all_maximal", "lex_maximal", "all_lex_maximal"):
        assert getattr(p1, meth)().indices.tolist() == getattr(p2, meth)().indices.tolist()
    assert p1.all_maximal().indices.tolist() == ref_front_pairwise(V, above_matrix(names, edges))
    # metric_names relabels columns, minimize flips signs
    perm = rng.permutation(6)
    p3 = PosetalProblem.from_matrix(-V[:, perm], poset, metric_names=[names[j] for j in perm], minimize=names)
    np.testing.assert_array_equal(p3.values, V)
    assert p3.all_maximal().indices.tolist() == p1.all_maximal().indices.tolist()


def test_minimize_equals_negation():
    rng = np.random.default_rng(1)
    names, edges = safety_rules(3, 2)
    poset = Poset(names, edges)
    V = rng.normal(size=(500, len(names)))
    costs = {"perf0", "rule1"}
    flip = np.array([-1.0 if n in costs else 1.0 for n in names])
    a = PosetalProblem.from_matrix(V * flip, poset, minimize=costs)
    b = PosetalProblem.from_matrix(V, poset)
    for atol in (0.0, 0.3):
        a = PosetalProblem.from_matrix(V * flip, poset, minimize=costs, atol=atol)
        b = PosetalProblem.from_matrix(V, poset, atol=atol)
        assert a.all_maximal().indices.tolist() == b.all_maximal().indices.tolist()
        assert a.all_lex_maximal().indices.tolist() == b.all_lex_maximal().indices.tolist()
        assert a.one_maximal() == b.one_maximal()


def test_atol_grid():
    poset = Poset.chain(["a", "b"])  # a above b
    V = np.array([[1.0, 0.0], [1.0 + 1e-9, -5.0]])
    assert PosetalProblem.from_matrix(V, poset).all_maximal().indices.tolist() == [1]
    p = PosetalProblem.from_matrix(V, poset, atol=1e-6)
    assert p.all_maximal().indices.tolist() == [0]
    assert p.compare(0, 1) is Relation.BETTER
    np.testing.assert_array_equal(p.values, V)  # values are reported before rounding


def test_compare_matches_bruteforce():
    rng = np.random.default_rng(2)
    names, edges = random_dag(5, 0.4, rng)
    above = above_matrix(names, edges)
    V = gen_values("quantized", 40, 5, rng)
    prob = PosetalProblem.from_matrix(V, Poset(names, edges))
    leq = ref_leq(V, V, above)
    for i in range(40):
        for j in range(40):
            rel = prob.compare(i, j)
            expect = {
                (True, True): Relation.EQUIVALENT,
                (True, False): Relation.WORSE,
                (False, True): Relation.BETTER,
                (False, False): Relation.INCOMPARABLE,
            }[bool(leq[i, j]), bool(leq[j, i])]
            assert rel is expect
            assert prob.leq(i, j) == leq[i, j]
            assert prob.dominates(i, j) == (expect is Relation.BETTER)


def test_unhashable_actions_and_lookup():
    acts = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.5, 0.5])]
    prob = PosetalProblem(acts, {"a": lambda v: v[0], "b": lambda v: v[1]}, Poset.antichain(["a", "b"]))
    lex = prob.all_lex_maximal()
    assert lex.indices.tolist() == [0, 1]
    assert prob.index(acts[2]) == 2
    assert prob.index(np.array([0.0, 1.0])) == 1  # equality fallback
    assert prob.compare(acts[0], acts[1]) is Relation.INCOMPARABLE
    with pytest.raises(KeyError):
        prob.index(np.array([9.0, 9.0]))


def test_nan_and_validation_errors():
    poset = Poset.antichain(["a", "b"])
    with pytest.raises(ValueError, match="NaN"):
        PosetalProblem(["x", "y"], {"a": lambda s: 1.0, "b": lambda s: float("nan") if s == "y" else 0.0}, poset)
    with pytest.raises(ValueError, match="NaN"):
        PosetalProblem.from_matrix([[0.0, np.nan]], poset)
    with pytest.raises(ValueError):
        PosetalProblem([1], {"a": lambda s: 1.0}, poset)  # metric names do not match
    with pytest.raises(ValueError):
        PosetalProblem([], {"a": lambda s: 1.0, "b": lambda s: 1.0}, poset)
    with pytest.raises(ValueError):
        PosetalProblem.from_matrix(np.zeros((2, 3)), poset)
    with pytest.raises(ValueError):
        PosetalProblem.from_matrix(np.zeros((2, 2)), poset, minimize=["zzz"])
    with pytest.raises(ValueError):
        PosetalProblem.from_matrix(np.zeros((2, 2)), poset, actions=[1])
    with pytest.raises(ValueError):
        PosetalProblem.from_matrix(np.zeros((2, 2)), poset, atol=-1)
    with pytest.raises(TypeError):
        Metric("a", 3)  # type: ignore[arg-type]


def test_one_maximal_extension_and_lex_maximal():
    V = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    prob = PosetalProblem.from_matrix(V, Poset.antichain(["a", "b"]), actions=["p", "q", "r"])
    assert prob.one_maximal().action == "p"
    assert prob.one_maximal(extension=["b", "a"]).action == "q"
    assert prob.lex_maximal().actions == ["p", "r"]  # all copies of the lex max
    assert prob.lex_maximal(["b", "a"]).actions == ["q"]
    assert "p" in prob.all_maximal() and "zzz" not in prob.all_maximal()
