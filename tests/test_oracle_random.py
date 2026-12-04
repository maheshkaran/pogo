"""Fast solvers vs a brute-force oracle on many random small instances.

Oracle: pairwise comparisons from the definition of the induced preorder (scalar loops),
and LexMax by enumerating every linear extension (plain recursion over the poset).
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import (
    all_extensions,
    assert_witnesses,
    lex_argmax_rows,
    random_dag,
    ref_front_pairwise,
    ref_leq_scalar,
    ref_lex_max,
)

from pogo import Poset, PosetalProblem, Relation, all_lex_maximal, all_maximal, lex_argmax, one_maximal

N_INSTANCES = 500


def _instance(rng: np.random.Generator):
    k = int(rng.integers(1, 7))
    shape = rng.choice(["antichain", "chain", "random", "levels"])
    names = [f"m{i}" for i in range(k)]
    if shape == "antichain":
        poset = Poset.antichain(names)
    elif shape == "chain":
        poset = Poset.chain(list(rng.permutation(names)))
    elif shape == "levels":
        cuts = (
            sorted(rng.choice(np.arange(1, k), size=min(k - 1, int(rng.integers(0, 3))), replace=False))
            if k > 1
            else []
        )
        perm = list(rng.permutation(names))
        bounds = [0, *[int(c) for c in cuts], k]
        poset = Poset.from_levels([perm[a:b] for a, b in zip(bounds[:-1], bounds[1:])]).reorder(names)
    else:
        n_, e_ = random_dag(k, float(rng.uniform(0, 0.9)), rng)
        poset = Poset(n_, e_)
    n = int(rng.integers(1, 41))
    kind = rng.choice(["continuous", "quantized", "binary", "duplicates", "grid"])
    if kind == "continuous":
        V = rng.normal(size=(n, k))
    elif kind == "quantized":
        V = rng.integers(0, 3, size=(n, k)).astype(float)
    elif kind == "binary":
        V = rng.integers(0, 2, size=(n, k)).astype(float)
    elif kind == "duplicates":
        pool = rng.integers(0, 4, size=(max(1, n // 5), k)).astype(float)
        V = pool[rng.integers(0, len(pool), size=n)]
    else:  # continuous data that only ties after rounding to a grid
        V = rng.uniform(0, 3, size=(n, k))
    atol = float(rng.choice([0.0, 0.0, 0.5, 1.0])) if kind in ("grid", "continuous") else 0.0
    return poset, V, atol


@pytest.mark.parametrize("seed", range(4))
def test_fast_solvers_match_bruteforce(seed):
    rng = np.random.default_rng(1000 + seed)
    for t in range(N_INSTANCES):
        poset, V, atol = _instance(rng)
        G = np.round(V / atol) if atol > 0 else V  # the grid the oracle works on
        above = poset.above
        ctx = (seed, t, poset, atol)
        front = ref_front_pairwise(G, above)
        assert all_maximal(V, poset, atol=atol).tolist() == front, ctx
        exts = all_extensions(above)
        lex = ref_lex_max(G, exts)
        res = all_lex_maximal(V, poset, atol=atol)
        assert res.indices.tolist() == lex, ctx
        assert_witnesses(G, res, above)
        assert set(lex) <= set(front)
        for e in exts[:: max(1, len(exts) // 4)]:
            i = one_maximal(V, poset, atol=atol, extension=e)
            rows = lex_argmax_rows(G, e)
            assert i == rows[0], ctx
            assert lex_argmax(V, poset, atol=atol, extension=e).tolist() == rows.tolist()
        # object layer: minimise a random subset of metrics on negated columns
        flip = rng.random(poset.k) < 0.5
        mins = [n for n, f in zip(poset.names, flip) if f]
        prob = PosetalProblem.from_matrix(np.where(flip, -V, V), poset, minimize=mins, atol=atol)
        assert prob.all_maximal().indices.tolist() == front, ctx
        assert prob.all_lex_maximal().indices.tolist() == lex, ctx
        for _ in range(5):
            a, b = (int(x) for x in rng.integers(0, len(V), size=2))
            ab, ba = ref_leq_scalar(G[a], G[b], above), ref_leq_scalar(G[b], G[a], above)
            expect = {
                (True, True): Relation.EQUIVALENT,
                (True, False): Relation.WORSE,
                (False, True): Relation.BETTER,
                (False, False): Relation.INCOMPARABLE,
            }[ab, ba]
            assert prob.compare(a, b) is expect, ctx
