"""Array-level solver tests, ported from the test suite of the original single-file solver.

Every comparison is against the brute-force oracles in ``helpers.py``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from helpers import (
    KINDS,
    above_matrix,
    all_extensions,
    antichain,
    assert_front_certificate,
    assert_witnesses,
    chain,
    diamond,
    families,
    gen_values,
    levels,
    lex_argmax_rows,
    lex_less,
    naive_lex_member,
    names_,
    random_dag,
    random_extension,
    ref_front,
    ref_front_pairwise,
    ref_leq,
    ref_leq_scalar,
    ref_lex_max,
    safety_rules,
    small_families,
)

from pogo import (
    LexMaxResult,
    Poset,
    all_lex_maximal,
    all_maximal,
    best_response_mask,
    best_response_tensor,
    induced_leq,
    lex_argmax,
    one_maximal,
)

P = Poset

# ---------------------------------------------------------------------------------------
# Semantics / structure
# ---------------------------------------------------------------------------------------


def test_hasse_direction_and_larger_is_better():
    names = ["collision", "perf"]
    po = P(names, [("perf", "collision")])
    assert po.above[0, 1] and not po.above[1, 0]  # collision above perf
    assert po.extension_indices == (0, 1)
    assert po.hasse_edges == [("perf", "collision")]
    V = np.array([[0.0, 5.0], [1.0, 0.0]])  # row 1 wins on the top metric
    assert induced_leq(V[0], V[1], po) and not induced_leq(V[1], V[0], po)
    assert ref_leq_scalar(V[0], V[1], po.above) and not ref_leq_scalar(V[1], V[0], po.above)
    assert one_maximal(V, po) == 1
    assert list(all_maximal(V, po)) == [1]


class _Graph:
    """Minimal graph object (nodes + edges), standing in for a networkx DiGraph."""

    def __init__(self, nodes, edges):
        self.nodes, self.edges = list(nodes), list(edges)


def test_structure_inputs_agree():
    rng = np.random.default_rng(1)
    names, edges = random_dag(10, 0.4, rng)
    idx = {n: i for i, n in enumerate(names)}
    ref = above_matrix(names, edges)
    variants = [
        P(names, edges),
        P(names, [(idx[a], idx[b]) for a, b in edges]),
        P.from_graph(_Graph(names, edges)),
        P.coerce(edges, names),
        P.coerce(P(names, edges)),
        P.coerce(_Graph(reversed(names), edges), names),
        P(list(reversed(names)), edges).reorder(names),
    ]
    for s in variants:
        assert s.names == tuple(names)
        np.testing.assert_array_equal(s.above, ref)
        rank = {c: r for r, c in enumerate(s.extension_indices)}
        assert all(rank[i] < rank[j] for i, j in zip(*np.nonzero(ref)))
    assert sorted(P(names, edges).hasse_edges) == sorted(edges)  # Hasse round trip


def test_structure_rejects_bad_input():
    with pytest.raises(ValueError):
        P(["a", "b"], [("a", "b"), ("b", "a")])  # cycle
    with pytest.raises(ValueError):
        P(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])  # longer cycle
    with pytest.raises(ValueError):
        P(["a", "b"], [("a", "c")])  # unknown metric
    with pytest.raises(ValueError):
        P(["a", "b"], [("a", "b")], extension=[0, 1])  # b must come first
    with pytest.raises(ValueError):
        P(["a", "a"], [])  # duplicate names
    with pytest.raises(ValueError):
        P(["a", "b"], []).reorder(["a", "c"])  # order over other metrics
    with pytest.raises(ValueError):
        one_maximal(np.array([[np.nan, 1.0]]), P(["a", "b"]))
    with pytest.raises(ValueError):
        all_maximal(np.zeros((3, 3)), P(["a", "b"]))
    with pytest.raises(TypeError):
        all_maximal(np.zeros((3, 2)), [("a", "b")])  # type: ignore[arg-type]


def test_index_pair_relations():
    """Relations given as column-index pairs (was: the repo Preference wrapper test)."""
    names = [f"x{i}" for i in range(4)]
    po = P(names, {(0, 1), (1, 3), (2, 3)})
    edges = [("x0", "x1"), ("x1", "x3"), ("x2", "x3")]
    np.testing.assert_array_equal(po.above, above_matrix(names, edges))
    V = gen_values("quantized", 300, 4, np.random.default_rng(2))
    assert list(all_maximal(V, po)) == ref_front(V, above_matrix(names, edges))


def test_leq_kernel_matches_definition():
    rng = np.random.default_rng(3)
    checks = 0
    for _, (names, edges) in families(rng):
        above = above_matrix(names, edges)
        V = gen_values("quantized", 40, len(names), rng)
        mine = induced_leq(V[:, None, :], V[None, :, :], P(names, edges))
        np.testing.assert_array_equal(mine, ref_leq(V, V, above))
        for i, j in itertools.product(range(len(V)), repeat=2):
            assert mine[i, j] == ref_leq_scalar(V[i], V[j], above)
            checks += 1
    assert checks > 10_000


# ---------------------------------------------------------------------------------------
# The linear-extension lemma, empirically
# ---------------------------------------------------------------------------------------


def test_lemma_strictly_better_implies_lex_greater_under_every_extension():
    rng = np.random.default_rng(4)
    checked = 0
    for trial in range(60):
        k = int(rng.integers(2, 9))
        names, edges = random_dag(k, float(rng.uniform(0.1, 0.8)), rng)
        above = above_matrix(names, edges)
        V = gen_values(KINDS[trial % len(KINDS)], 60, k, rng)
        leq = ref_leq(V, V, above)
        strict = leq & ~leq.T
        same = (V[:, None, :] == V[None, :, :]).all(-1)
        assert ((leq & leq.T) == same).all()  # equivalence classes are identical vectors
        for _ in range(4):
            ext = random_extension(above, rng)
            for a, b in zip(*np.nonzero(strict)):  # V[a] < V[b]
                assert lex_less(V[a], V[b], ext)
                checked += 1
            # hence the lexicographic argmax is maximal
            best = one_maximal(V, P(names, edges), extension=ext)
            assert not strict[best].any()
    assert checked > 20_000


# ---------------------------------------------------------------------------------------
# Correctness against the brute-force oracles
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_small_vs_bruteforce(kind):
    rng = np.random.default_rng(sum(map(ord, kind)))
    for fam, (names, edges) in families(rng):
        above = above_matrix(names, edges)
        po = P(names, edges)
        for n in (1, 2, 7, 60, 150):
            V = gen_values(kind, n, len(names), rng)
            front = list(all_maximal(V, po))
            assert front == ref_front(V, above), (fam, n)
            if n <= 60:
                assert front == ref_front_pairwise(V, above), (fam, n)
            assert one_maximal(V, po) in front


def test_chain_is_lex_argmax_and_antichain_is_pareto():
    rng = np.random.default_rng(5)
    V = gen_values("quantized", 2000, 5, rng)
    names, edges = chain(5)  # m4 highest priority
    keys = V[:, ::-1]
    best = max(map(tuple, keys))
    expect = [i for i in range(len(V)) if tuple(keys[i]) == best]
    assert list(all_maximal(V, P(names, edges))) == expect  # ties: all copies
    assert list(lex_argmax(V, P(names, edges))) == expect
    names, edges = antichain(5)
    pareto = [i for i in range(len(V)) if not ((V >= V[i]).all(1) & (V > V[i]).any(1)).any()]
    assert list(all_maximal(V, P(names, edges))) == pareto


@pytest.mark.parametrize("k", [20, 35, 50])
def test_wide_deep_random_posets(k):
    rng = np.random.default_rng(k)
    for p in (0.03, 0.1, 0.3):
        names, edges = random_dag(k, p, rng)
        above = above_matrix(names, edges)
        po = P(names, edges)
        for kind in ("binary", "quantized", "duplicates"):
            V = gen_values(kind, 800, k, rng)
            front = list(all_maximal(V, po))
            assert front == ref_front(V, above)
            assert one_maximal(V, po) in front
    names, edges = random_dag(k, 0.1, rng)
    V = gen_values("quantized", 120, k, rng)
    assert list(all_maximal(V, P(names, edges))) == ref_front_pairwise(V, above_matrix(names, edges))


# ---------------------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------------------


def test_permutation_invariance_and_extension_independence():
    rng = np.random.default_rng(6)
    for _, (names, edges) in families(rng):
        above = above_matrix(names, edges)
        po = P(names, edges)
        for kind in KINDS:
            V = gen_values(kind, 400, len(names), rng)
            front = set(all_maximal(V, po).tolist())
            perm = rng.permutation(len(V))
            assert set(perm[all_maximal(V[perm], po)].tolist()) == front
            for _ in range(3):
                ext = random_extension(above, rng)
                assert set(all_maximal(V, po, extension=ext).tolist()) == front
                assert one_maximal(V, po, extension=ext) in front
                assert perm[one_maximal(V[perm], po, extension=ext)] in front


def test_ties_duplicates_all_maximal():
    names, edges = safety_rules()
    po = P(names, edges)
    rng = np.random.default_rng(7)
    V = gen_values("duplicates", 500, len(names), rng)
    front = all_maximal(V, po)
    vecs = {tuple(r) for r in V[front]}
    # every copy of a maximal vector is maximal
    assert set(front.tolist()) == {i for i in range(len(V)) if tuple(V[i]) in vecs}
    V2 = np.vstack([V, V])  # duplicating everything doubles the front
    assert len(all_maximal(V2, po)) == 2 * len(front)


def test_atol_quantizes():
    names, edges = chain(2)  # m1 above m0
    po = P(names, edges)
    V = np.array([[5.0, 1.0], [0.0, 1.0 + 1e-9]])
    assert list(all_maximal(V, po)) == [1]  # exact: 1e-9 decides
    assert list(all_maximal(V, po, atol=1e-6)) == [0]  # tie on m1, m0 decides
    assert one_maximal(V, po, atol=1e-6) == 0
    rng = np.random.default_rng(8)
    names, edges = random_dag(8, 0.3, rng)
    po = P(names, edges)
    V = rng.normal(size=(3000, 8))
    np.testing.assert_array_equal(all_maximal(V, po, atol=0.25), all_maximal(np.round(V / 0.25), po))


def test_atol_is_a_grid_not_a_pairwise_tolerance():
    """atol > 0 rounds to the grid round(v / atol) (numpy: half to even); it is not the
    intransitive pairwise rule |a - b| <= atol."""
    po = P(["a", "b"], [("b", "a")])  # a above b
    # a values 0.0, 0.4, 0.8 with atol=1: cells 0, 0, 1 -> rows 0 and 1 tie on a, row 2 wins
    V = np.array([[0.0, 9.0], [0.4, 5.0], [0.8, 0.0]])
    assert list(all_maximal(V, po, atol=1.0)) == [2]
    # under a pairwise |a-b|<=1 rule all three a-values would tie and row 0 (b=9) would win
    # half-to-even rounding at the cell boundary: 0.5 -> 0, 1.5 -> 2
    V = np.array([[0.5, 1.0], [0.0, 0.0], [1.5, 0.0]])
    assert list(all_maximal(V, po, atol=1.0)) == [2]
    assert list(all_maximal(V[:2], po, atol=1.0)) == [0]  # 0.5 and 0.0 share cell 0; b decides


def test_infinities_are_valid_values():
    po = P(["a", "b"], [("b", "a")])
    V = np.array([[-np.inf, 5.0], [np.inf, -np.inf], [np.inf, 0.0]])
    assert list(all_maximal(V, po)) == [2]
    assert one_maximal(V, po) == 2
    assert all_lex_maximal(V, po).indices.tolist() == [2]


# ---------------------------------------------------------------------------------------
# Dense action spaces
# ---------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["continuous", "quantized"])
def test_one_maximal_dense_1e6(kind):
    rng = np.random.default_rng(9)
    names, edges = random_dag(24, 0.1, rng)
    above = above_matrix(names, edges)
    V = gen_values(kind, 1_000_000, 24, rng)
    best = one_maximal(V, P(names, edges))
    x = V[best : best + 1]
    for s in range(0, len(V), 200_000):
        Y = V[s : s + 200_000]
        beaten = ref_leq(x, Y, above)[0] & ~(Y == x).all(1)
        assert not beaten.any()


def test_one_maximal_safety_rules_poset_dense():
    rng = np.random.default_rng(10)
    names, edges = safety_rules(n_rules=6, n_perf=3)
    po = P(names, edges)
    V = gen_values("quantized", 300_000, len(names), rng)
    best = one_maximal(V, po)
    assert best in set(all_maximal(V, po).tolist())


@pytest.mark.slow
@pytest.mark.parametrize("family", ["safety_rules", "levels", "dag"])
def test_all_maximal_dense_1e5_certificate(family):
    rng = np.random.default_rng(11)
    names, edges = {
        "safety_rules": safety_rules(5, 2),
        "levels": levels([3, 4, 3]),
        "dag": random_dag(12, 0.15, rng),
    }[family]
    above = above_matrix(names, edges)
    V = gen_values("quantized", 100_000, len(names), rng)
    front = all_maximal(V, P(names, edges))
    assert 0 < len(front) < 5000
    assert_front_certificate(V, front, above)


@pytest.mark.parametrize("family", ["antichain", "dag", "safety_rules"])
def test_all_maximal_adversarial_large_front_bruteforce(family):
    rng = np.random.default_rng(12)
    names, edges = {"antichain": antichain(6), "dag": random_dag(6, 0.3, rng), "safety_rules": safety_rules(3, 2)}[
        family
    ]
    V = gen_values("anticorrelated", 4000, len(names), rng)
    if family == "safety_rules":
        V[:, 0] = 0.0  # all collision-free, so the rule level carries the conflict
    front = list(all_maximal(V, P(names, edges)))
    assert front == ref_front(V, above_matrix(names, edges))
    assert len(front) > 100
    if family == "antichain":
        assert len(front) == len(V)


def test_all_maximal_adversarial_known_front_2e4():
    """Top level is an antichain of simplex coordinates: every row is maximal."""
    rng = np.random.default_rng(13)
    names, edges = levels([4, 3])
    V = np.hstack([rng.dirichlet(np.ones(4), size=20_000), rng.normal(size=(20_000, 3))])
    assert len(all_maximal(V, P(names, edges))) == 20_000


# ---------------------------------------------------------------------------------------
# Best responses on payoff tensors
# ---------------------------------------------------------------------------------------


def _random_tensors(rng, n_players=2, n_actions=5, quant=3):
    ids = [f"P{i}" for i in range(n_players)]
    sizes = [n_actions + i for i in range(n_players)]
    tensors, posets = {}, {}
    for pi, pid in enumerate(ids):
        names, edges = [safety_rules(2, 1), diamond(), random_dag(4, 0.5, rng, "q")][pi % 3]
        names = [f"{pid}.{n}" for n in names]
        edges = [(f"{pid}.{a}", f"{pid}.{b}") for a, b in edges]
        tensors[pid] = rng.integers(0, quant, size=(*sizes, len(names))).astype(float)
        posets[pid] = P(names, edges)
    return ids, sizes, tensors, posets


def _ref_br(T: np.ndarray, axis: int, joint, above) -> set[int]:
    idx = list(joint)
    idx[axis] = slice(None)
    return set(ref_front_pairwise(T[tuple(idx)], above))


@pytest.mark.parametrize("n_players", [2, 3])
def test_best_response_matches_bruteforce(n_players):
    rng = np.random.default_rng(14 + n_players)
    ids, sizes, tensors, posets = _random_tensors(rng, n_players=n_players)
    masks = {}
    brs = {}
    for axis, pid in enumerate(ids):
        po = posets[pid]
        masks[pid] = best_response_mask(tensors[pid], axis, po)
        for joint in itertools.product(*[range(s) for s in sizes]):
            ref = _ref_br(tensors[pid], axis, joint, po.above)
            brs[pid, joint] = ref
            assert set(best_response_tensor(tensors[pid], axis, joint, po).tolist()) == ref
            others = [a for i, a in enumerate(joint) if i != axis]
            assert set(best_response_tensor(tensors[pid], axis, others, po).tolist()) == ref
            assert masks[pid][joint] == (joint[axis] in ref)
    ne_mask = np.logical_and.reduce([masks[pid] for pid in ids])
    mine = {tuple(int(a) for a in j) for j in zip(*np.nonzero(ne_mask))}
    ref_ne = {
        joint
        for joint in itertools.product(*[range(s) for s in sizes])
        if all(joint[ax] in brs[pid, joint] for ax, pid in enumerate(ids))
    }
    assert mine == ref_ne


def test_best_response_mask_atol_and_validation():
    rng = np.random.default_rng(15)
    po = P(*diamond())
    T = rng.normal(size=(4, 5, 4))
    np.testing.assert_array_equal(best_response_mask(T, 1, po, atol=0.5), best_response_mask(np.round(T / 0.5), 1, po))
    np.testing.assert_array_equal(best_response_mask(T, -1, po), best_response_mask(T, 1, po))
    T[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        best_response_mask(T, 0, po)
    with pytest.raises(ValueError):
        best_response_mask(np.zeros((2, 2, 3)), 0, po)
    with pytest.raises(ValueError):
        best_response_mask(np.zeros((2, 2, 4)), 2, po)


# ---------------------------------------------------------------------------------------
# LexMax: union over all linear extensions of the lexicographic argmax
# ---------------------------------------------------------------------------------------


def test_lex_max_example():
    V = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.6]])
    names, edges = antichain(2)
    res = all_lex_maximal(V, P(names, edges))
    assert isinstance(res, LexMaxResult)
    assert res.indices.tolist() == [0, 1]
    assert all_maximal(V, P(names, edges)).tolist() == [0, 1, 2]
    assert res.witnesses.tolist() == [[0, 1], [1, 0]]
    names, edges = chain(2)  # m1 above m0: only (0, 1) survives
    assert all_lex_maximal(V, P(names, edges)).indices.tolist() == [1]


@pytest.mark.parametrize("kind", KINDS)
def test_lex_max_vs_extension_enumeration(kind):
    rng = np.random.default_rng(100 + sum(map(ord, kind)))
    n_ext = 0
    for fam, (names, edges) in small_families(rng):
        above = above_matrix(names, edges)
        po = P(names, edges)
        exts = all_extensions(above)
        n_ext += len(exts)
        for n in (1, 2, 7, 60, 150):
            V = gen_values(kind, n, len(names), rng)
            res = all_lex_maximal(V, po)
            assert res.indices.tolist() == ref_lex_max(V, exts), (fam, n)
            assert_witnesses(V, res, above)
            front = set(all_maximal(V, po).tolist())
            assert set(res.indices.tolist()) <= front
            for e in exts[:: max(1, len(exts) // 5)]:
                assert one_maximal(V, po, extension=e) in set(res.indices.tolist())
    assert n_ext > 2000  # the oracle really enumerates


def test_lex_max_random_posets_vs_enumeration():
    rng = np.random.default_rng(101)
    for trial in range(40):
        k = int(rng.integers(2, 9))
        names, edges = random_dag(k, float(rng.uniform(0.3 if k == 8 else 0.0, 0.8)), rng)
        above = above_matrix(names, edges)
        exts = all_extensions(above)
        V = gen_values(KINDS[trial % len(KINDS)], int(rng.integers(1, 200)), k, rng)
        res = all_lex_maximal(V, P(names, edges))
        assert res.indices.tolist() == ref_lex_max(V, exts), trial
        assert_witnesses(V, res, above)


def test_lex_max_chain_is_all_maximal():
    rng = np.random.default_rng(102)
    names, edges = chain(5)
    po = P(names, edges)
    for kind in KINDS:
        V = gen_values(kind, 2000, 5, rng)
        res = all_lex_maximal(V, po)
        best = V[one_maximal(V, po)]
        assert res.indices.tolist() == all_maximal(V, po).tolist()
        assert res.indices.tolist() == np.flatnonzero((V == best).all(axis=1)).tolist()
        assert (res.witnesses == [4, 3, 2, 1, 0]).all()


def test_lex_max_antichain_all_orders():
    """Antichain: LexMax = union of the lex optima over all k! orders (itertools)."""
    rng = np.random.default_rng(103)
    for k in range(1, 7):
        names, edges = antichain(k)
        po = P(names, edges)
        for kind in KINDS:
            V = gen_values(kind, 300, k, rng)
            res = all_lex_maximal(V, po)
            assert res.indices.tolist() == ref_lex_max(V, itertools.permutations(range(k)))
            assert_witnesses(V, res, np.zeros((k, k), dtype=bool))
            if kind == "anticorrelated" and k >= 2:  # simplex points: everything is Pareto
                assert len(all_maximal(V, po)) == 300
                assert res.indices.tolist() == sorted(set(np.argmax(V, axis=0).tolist()))


def test_lex_max_properties():
    """one_maximal(any L) in LexMax <= all_maximal; row-permutation and extension invariance;
    monotone in the poset (more edges -> smaller LexMax); atol = pre-rounding; copies."""
    rng = np.random.default_rng(104)
    for _, (names, edges) in families(rng):
        above = above_matrix(names, edges)
        po = P(names, edges)
        k = len(names)
        for kind in KINDS:
            V = gen_values(kind, 400, k, rng)
            res = all_lex_maximal(V, po)
            lex = set(res.indices.tolist())
            assert lex <= set(all_maximal(V, po).tolist())
            assert_witnesses(V, res, above)
            perm = rng.permutation(len(V))
            assert set(perm[all_lex_maximal(V[perm], po).indices].tolist()) == lex
            for _ in range(3):
                ext = random_extension(above, rng)
                assert one_maximal(V, po, extension=ext) in lex
                re = all_lex_maximal(V, po, extension=ext)
                assert set(re.indices.tolist()) == lex
                # more edges: a random set of pairs consistent with ext (stays acyclic)
                pairs = [(names[ext[j]], names[ext[i]]) for i, j in itertools.combinations(range(k), 2)]
                extra = [pairs[q] for q in np.flatnonzero(rng.random(len(pairs)) < 0.3)]
                more = all_lex_maximal(V, P(names, list(edges) + extra))
                assert set(more.indices.tolist()) <= lex
                assert_witnesses(V, more, above_matrix(names, list(edges) + extra))
                # the full chain along ext: LexMax = argmax under ext
                chain_ext = [(names[ext[i + 1]], names[ext[i]]) for i in range(k - 1)]
                full = all_lex_maximal(V, P(names, chain_ext))
                assert full.indices.tolist() == lex_argmax_rows(V, ext).tolist()
                assert lex_argmax(V, po, extension=ext).tolist() == lex_argmax_rows(V, ext).tolist()
            # copies: duplicating every row duplicates LexMax
            V2 = np.vstack([V, V])
            assert all_lex_maximal(V2, po).indices.tolist() == sorted(list(lex) + [i + len(V) for i in lex])
    names, edges = random_dag(8, 0.3, rng)
    po = P(names, edges)
    V = rng.normal(size=(3000, 8))
    a = all_lex_maximal(V, po, atol=0.25)
    b = all_lex_maximal(np.round(V / 0.25), po)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(a.witnesses, b.witnesses)
    same = np.full((7, k := 3), 1.5)
    r = all_lex_maximal(same, P(names_(k)))
    assert r.indices.tolist() == list(range(7))
    with pytest.raises(ValueError):
        all_lex_maximal(np.array([[np.nan, 1.0]]), P(["a", "b"]))
    with pytest.raises(ValueError):
        all_lex_maximal(np.zeros((0, 2)), P(["a", "b"]))


def test_lex_max_strictly_smaller_on_safety_rules_shape():
    """safety > incomparable rules > performance: LexMax is usually a strict
    subset of the front and a strict superset of one copy class."""
    rng = np.random.default_rng(105)
    names, edges = safety_rules(4, 2)
    po = P(names, edges)
    strict_lo = strict_hi = 0
    for _ in range(20):
        V = np.hstack(
            [
                np.where(rng.random((500, 1)) < 0.9, 0.0, -1.0),  # collision flag
                rng.integers(0, 8, size=(500, 4)).astype(float),  # graded rule robustness
                rng.normal(size=(500, 2)),  # performance
            ]
        )
        lex = all_lex_maximal(V, po).indices
        front = all_maximal(V, po)
        one = V[one_maximal(V, po)]
        n_one = int((V == one).all(axis=1).sum())
        strict_hi += len(lex) < len(front)
        strict_lo += len(lex) > n_one
    assert strict_hi >= 8 and strict_lo >= 15


@pytest.mark.slow
@pytest.mark.parametrize("family", ["safety_rules", "levels", "dag", "antichain", "binary_dag"])
def test_lex_max_dense_1e5_naive(family):
    rng = np.random.default_rng(106)
    names, edges = {
        "safety_rules": safety_rules(5, 2),
        "levels": levels([3, 4, 3]),
        "dag": random_dag(12, 0.15, rng),
        "antichain": antichain(6),
        "binary_dag": random_dag(16, 0.1, rng),
    }[family]
    above = above_matrix(names, edges)
    po = P(names, edges)
    kind = "binary" if family == "binary_dag" else "quantized"
    V = gen_values(kind, 100_000, len(names), rng)
    res = all_lex_maximal(V, po)
    front = all_maximal(V, po)
    F, inv = np.unique(V[front], axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    member = np.array([naive_lex_member(x, F, above) for x in F])
    assert res.indices.tolist() == front[member[inv]].tolist()
    assert 0 < len(res.indices) <= len(front)
    assert_witnesses(V, res, above)  # soundness against all 1e5 rows, not just the front


def test_two_metric_front_keeps_copies_and_infinite_record_lows():
    values = np.array([[3, -np.inf], [2, 0], [2, -0.0], [1, 0], [0, np.inf]])
    for ext in ([0, 1], [1, 0]):
        assert all_maximal(values, P(["a", "b"]), extension=ext).tolist() == [0, 1, 2, 4]


def test_complete_layer_requires_joint_maximum_and_coverage():
    # The third row loses on b but wins on c. Only a has priority over c.
    values = np.array([[2, 2, 0], [1, 1, 2], [2, 1, 1]])
    names = ["a", "b", "c"]
    assert all_maximal(values, P(names, [("c", "a")])).tolist() == [0, 2]
    # Complete coverage permits peeling the joint maximum, including its copies.
    complete = P(names, [("c", "a"), ("c", "b")])
    values = np.vstack([values, values[0]])
    assert all_maximal(values, complete).tolist() == [0, 3]
    assert all_lex_maximal(values, complete).indices.tolist() == [0, 3]


def test_unique_top_winner_can_witness_multiple_extensions():
    values = np.array([[1, 2, 3, 0], [1, 0, 0, 3], [0, 9, 9, 9]])
    names = ["priority", "a", "b", "c"]
    edges = [(col, "priority") for col in names[1:]]
    result = all_lex_maximal(values, P(names, edges), extension=[0, 3, 2, 1])
    assert result.indices.tolist() == [0, 1]
    assert_witnesses(values, result, above_matrix(names, edges))


def test_tied_top_vectors_need_lower_tier_comparisons():
    names = ["a", "b", "cost"]
    po = P(names, [("cost", "a"), ("cost", "b")])
    values = np.array([[2, 0, 0], [0, 2, 0], [1, 1, 2], [1, 0, 9], [1, 1, 1]])
    assert all_maximal(values[:-1], po).tolist() == [0, 1, 2]
    assert all_maximal(values, po).tolist() == [0, 1, 2]
