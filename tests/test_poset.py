from __future__ import annotations

import math

import numpy as np
import pytest
from helpers import above_matrix, all_extensions, extensions_by_permutation, random_dag, reduction

from pogo import Poset


def test_edge_direction_lower_higher():
    p = Poset(["safety", "rules", "comfort"], [("comfort", "rules"), ("rules", "safety")])
    assert p.is_higher("safety", "comfort")  # transitive
    assert p.is_higher("rules", "comfort") and not p.is_higher("comfort", "rules")
    assert p.extension == ("safety", "rules", "comfort")
    assert p.is_chain()
    assert p == Poset.chain(["safety", "rules", "comfort"])
    assert p.relations == [("comfort", "rules"), ("comfort", "safety"), ("rules", "safety")]
    assert p.hasse_edges == [("comfort", "rules"), ("rules", "safety")]
    assert p.top == ("safety",)
    assert p.higher_than("comfort") == ("safety", "rules")
    assert p.lower_than("safety") == ("rules", "comfort")


def test_constructors():
    a = Poset.antichain(["x", "y", "z"])
    assert not a.above.any() and a.count_linear_extensions() == 6 and a.top == ("x", "y", "z")
    lv = Poset.from_levels([["c"], ["r1", "r2"], ["p"]])
    assert lv.names == ("c", "r1", "r2", "p")
    assert lv.is_higher("c", "p") and not lv.comparable("r1", "r2")
    assert sorted(lv.linear_extensions()) == [("c", "r1", "r2", "p"), ("c", "r2", "r1", "p")]
    assert Poset.chain(["a"]).extension == ("a",)
    assert Poset([]).k == 0 and list(Poset([]).linear_extensions()) == [()]


def test_closure_and_reduction_match_reference():
    rng = np.random.default_rng(0)
    for _ in range(40):
        k = int(rng.integers(1, 12))
        names, edges = random_dag(k, float(rng.uniform(0, 0.8)), rng)
        p = Poset(names, edges)
        np.testing.assert_array_equal(p.above, above_matrix(names, edges))
        idx = {n: i for i, n in enumerate(names)}
        red = reduction(k, [(idx[a], idx[b]) for a, b in edges])
        assert p.hasse_edges == sorted((names[lo], names[hi]) for lo, hi in red)
        # extra transitive edges do not change anything
        q = Poset(names, edges + p.relations)
        assert q == p and hash(q) == hash(p)


def test_linear_extensions_enumeration_and_count():
    rng = np.random.default_rng(1)
    for _ in range(30):
        k = int(rng.integers(1, 7))
        names, edges = random_dag(k, float(rng.uniform(0, 0.7)), rng)
        p = Poset(names, edges)
        exts = list(p.linear_extension_indices())
        assert [list(e) for e in exts] == all_extensions(p.above)
        assert sorted(map(list, exts)) == sorted(extensions_by_permutation(p.above))
        assert p.count_linear_extensions() == len(exts)
        assert exts[0] == p.extension_indices  # canonical = lexicographically first
        for e in exts:
            assert p.is_linear_extension(e)
            assert p.with_extension(e).extension_indices == e
    assert Poset.antichain([f"m{i}" for i in range(9)]).count_linear_extensions() == math.factorial(9)


def test_canonical_extension_is_lexicographically_smallest_topological_order():
    p = Poset(["a", "b", "c", "d"], [("a", "d"), ("b", "c")])  # d > a, c > b
    # available first: c (2), d (3) -> c; then b (1) becomes available and is the smallest
    assert p.extension == ("c", "b", "d", "a")
    assert p.extension_indices == min(p.linear_extension_indices())


def test_extension_validation():
    p = Poset(["a", "b", "c"], [("a", "b")])  # b > a
    assert p.extension == ("b", "a", "c")
    assert p.with_extension(["c", "b", "a"]).extension == ("c", "b", "a")
    assert not p.is_linear_extension(["a", "b", "c"])
    assert not p.is_linear_extension(["a", "b"])
    assert not p.is_linear_extension(["b", "a", "zzz"])
    with pytest.raises(ValueError):
        p.with_extension(["a", "b", "c"])
    with pytest.raises(ValueError):
        Poset(["a", "b"], [("a", "b")], extension=["a", "b"])
    assert Poset(["a", "b", "c"], [("a", "b")], extension=["c", "b", "a"]).extension == ("c", "b", "a")


def test_reorder_and_index():
    p = Poset(["a", "b", "c"], [("a", "b"), ("b", "c")])
    q = p.reorder(["c", "a", "b"])
    assert q.names == ("c", "a", "b")
    assert q.is_higher("c", "a") and q.extension == p.extension
    assert q.index("a") == 1 and q.index(2) == 2
    assert "a" in q and "z" not in q and list(q) == ["c", "a", "b"] and len(q) == 3
    with pytest.raises(ValueError):
        q.index("z")
    with pytest.raises(ValueError):
        q.index(3)
    with pytest.raises(ValueError):
        q.index(True)  # bool is not an index


def test_bad_inputs():
    with pytest.raises(ValueError):
        Poset(["a", "b"], [("a", "b"), ("b", "a")])
    with pytest.raises(ValueError):
        Poset(["a", "b"], [("a",)])
    with pytest.raises(TypeError):
        Poset([1, 2])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        Poset.coerce([("a", "b")])  # names required
    assert Poset(["a", "b"], [("a", "a")]) == Poset.antichain(["a", "b"])  # self-pairs ignored
    assert repr(Poset.chain(["x", "y"])) == "Poset(['x', 'y'], [('y', 'x')])"


def test_above_is_read_only():
    p = Poset.chain(["a", "b"])
    with pytest.raises(ValueError):
        p.above[0, 1] = False
