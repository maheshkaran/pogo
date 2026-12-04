"""Poset families, data generators and brute-force oracles for the tests.

Everything here is written from the definitions and is independent of pogo's own code
(no pogo imports, no networkx): closure by Warshall, extensions by plain recursion,
the induced preorder by looping over metrics.
"""

from __future__ import annotations

import itertools

import numpy as np

# ---------------------------------------------------------------------------------------
# Poset families: (names, edges) with edges = (lower, higher) priority pairs
# ---------------------------------------------------------------------------------------


def names_(k: int, prefix: str = "m") -> list[str]:
    return [f"{prefix}{i}" for i in range(k)]


def chain(k: int):
    """m_{k-1} highest priority."""
    n = names_(k)
    return n, [(n[i], n[i + 1]) for i in range(k - 1)]


def antichain(k: int):
    return names_(k), []


def diamond():
    n = ["bottom", "left", "right", "top"]
    return n, [("bottom", "left"), ("bottom", "right"), ("left", "top"), ("right", "top")]


def warshall(k: int, pairs) -> np.ndarray:
    """above[i, j] (i strictly higher than j) from (lower_idx, higher_idx) pairs."""
    a = np.zeros((k, k), dtype=bool)
    for lo, hi in pairs:
        a[hi, lo] = True
    for m in range(k):
        for i in range(k):
            if a[i, m]:
                for j in range(k):
                    if a[m, j]:
                        a[i, j] = True
    return a


def reduction(k: int, pairs) -> list[tuple[int, int]]:
    """Transitive reduction of a DAG given by (lower, higher) index pairs."""
    a = warshall(k, pairs)
    out = []
    for hi in range(k):
        for lo in range(k):
            if a[hi, lo] and not any(a[hi, m] and a[m, lo] for m in range(k)):
                out.append((lo, hi))
    return out


def random_dag(k: int, p: float, rng: np.random.Generator, prefix: str = "m"):
    """Random partial order on k metrics, given by its transitive reduction (Hasse edges)."""
    n = names_(k, prefix)
    perm = rng.permutation(k)
    pairs = []
    for a, b in itertools.combinations(range(k), 2):
        if rng.random() < p:
            pairs.append((int(perm[a]), int(perm[b])))  # perm[a] lower, perm[b] higher
    return n, [(n[u], n[v]) for u, v in reduction(k, pairs)]


def disconnected(rng: np.random.Generator):
    n1, e1 = random_dag(6, 0.5, rng, "a")
    n2, e2 = chain(4)
    n3, e3 = diamond()
    return n1 + n2 + n3 + ["iso0", "iso1"], e1 + e2 + e3


def levels(sizes: list[int]):
    """Ordinal sum of antichains: every metric of level i is above every metric of level i+1."""
    names, lv = [], []
    for li, s in enumerate(sizes):
        lv.append([f"L{li}_{j}" for j in range(s)])
        names += lv[-1]
    edges = [(lo, hi) for i in range(len(lv) - 1) for hi in lv[i] for lo in lv[i + 1]]
    return names, edges


def safety_rules(n_rules: int = 4, n_perf: int = 2, partial_rules: bool = False):
    """collision > rules (incomparable among themselves) > performance metrics."""
    rules = [f"rule{i}" for i in range(n_rules)]
    perf = [f"perf{i}" for i in range(n_perf)]
    names = ["collision"] + rules + perf
    edges = [(r, "collision") for r in rules] + [(p, r) for r in rules for p in perf]
    if partial_rules and n_rules >= 3:
        edges.append((rules[2], rules[0]))  # one rule ranked above another
    return names, edges


def forest(k: int, rng: np.random.Generator):
    n = names_(k)
    return n, [(n[i], n[int(rng.integers(0, i))]) for i in range(1, k) if rng.random() < 0.8]


def families(rng: np.random.Generator):
    yield "chain", chain(5)
    yield "antichain", antichain(5)
    yield "diamond", diamond()
    yield "dag_sparse", random_dag(8, 0.2, rng)
    yield "dag_dense", random_dag(8, 0.6, rng)
    yield "disconnected", disconnected(rng)
    yield "levels", levels([2, 3, 2])
    yield "safety_rules", safety_rules()
    yield "safety_rules_partial", safety_rules(partial_rules=True)
    yield "forest", forest(9, rng)


def small_families(rng: np.random.Generator):
    """k <= 8, so every linear extension can be enumerated."""
    dn, de = diamond()
    yield "chain", chain(5)
    yield "antichain", antichain(5)
    yield "diamond", (dn, de)
    yield "dag_sparse", random_dag(7, 0.2, rng)
    yield "dag_dense", random_dag(8, 0.5, rng)
    yield "disconnected", (dn + ["c0", "c1", "iso0", "iso1"], de + [("c0", "c1")])
    yield "levels", levels([2, 3, 2])
    yield "safety_rules", safety_rules(4, 2)
    yield "safety_rules_partial", safety_rules(4, 2, partial_rules=True)
    yield "forest", forest(8, rng)


# ---------------------------------------------------------------------------------------
# Data generators
# ---------------------------------------------------------------------------------------


def gen_values(kind: str, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "continuous":
        return rng.normal(size=(n, k))
    if kind == "quantized":  # heavy ties
        return rng.integers(0, 3, size=(n, k)).astype(float)
    if kind == "duplicates":  # few distinct vectors, many copies
        pool = rng.integers(0, 4, size=(max(2, n // 8), k)).astype(float)
        return pool[rng.integers(0, len(pool), size=n)]
    if kind == "anticorrelated":  # points on a simplex: large fronts
        return rng.dirichlet(np.ones(k), size=n)
    if kind == "binary":
        return rng.integers(0, 2, size=(n, k)).astype(float)
    raise ValueError(kind)


KINDS = ["continuous", "quantized", "duplicates", "anticorrelated", "binary"]

# ---------------------------------------------------------------------------------------
# Oracles
# ---------------------------------------------------------------------------------------


def above_matrix(names, edges) -> np.ndarray:
    """above[i, j]: metric i strictly higher priority than j (Warshall closure)."""
    idx = {n: i for i, n in enumerate(names)}
    return warshall(len(names), [(idx[lo], idx[hi]) for lo, hi in edges])


def ref_leq_scalar(a, b, above) -> bool:
    """Definition, literally."""
    k = len(a)
    for m in range(k):
        if a[m] > b[m] and not any(above[mp, m] and a[mp] < b[mp] for mp in range(k)):
            return False
    return True


def ref_leq(X: np.ndarray, Y: np.ndarray, above: np.ndarray) -> np.ndarray:
    """(len X, len Y) matrix of X[i] <= Y[j], from the definition, looping over metrics."""
    out = np.ones((len(X), len(Y)), dtype=bool)
    win = X[:, None, :] < Y[None, :, :]
    for m in range(X.shape[1]):
        lose_m = X[:, None, m] > Y[None, :, m]
        witnessed = (win & above[:, m]).any(axis=-1)
        out &= ~(lose_m & ~witnessed)
    return out


def ref_front(V: np.ndarray, above: np.ndarray, chunk: int = 512) -> list[int]:
    """{x : no y with x < y} by brute force."""
    keep = []
    for s in range(0, len(V), chunk):
        X = V[s : s + chunk]
        xy = ref_leq(X, V, above)
        yx = ref_leq(V, X, above).T
        strictly_worse = xy & ~yx
        keep += [s + i for i in np.flatnonzero(~strictly_worse.any(axis=1))]
    return keep


def ref_front_pairwise(V: np.ndarray, above: np.ndarray) -> list[int]:
    """Fully scalar O(n^2 k^2) front (pairwise comparisons only), for small n."""
    n = len(V)
    out = []
    for i in range(n):
        if not any(
            ref_leq_scalar(V[i], V[j], above) and not ref_leq_scalar(V[j], V[i], above) for j in range(n) if j != i
        ):
            out.append(i)
    return out


def random_extension(above: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Random linear extension, highest priority first."""
    k = len(above)
    left = set(range(k))
    out = []
    while left:
        avail = sorted(m for m in left if not any(above[h, m] for h in left if h != m))
        pick = avail[int(rng.integers(0, len(avail)))]
        out.append(pick)
        left.remove(pick)
    return out


def all_extensions(above: np.ndarray) -> list[list[int]]:
    """Every linear extension, highest priority first (plain recursion)."""
    k = len(above)
    out: list[list[int]] = []

    def rec(seq: list[int], left: set[int]) -> None:
        if not left:
            out.append(list(seq))
            return
        for m in sorted(left):
            if not any(above[h, m] for h in left if h != m):
                seq.append(m)
                left.remove(m)
                rec(seq, left)
                left.add(m)
                seq.pop()

    rec([], set(range(k)))
    return out


def extensions_by_permutation(above: np.ndarray) -> list[list[int]]:
    """Every linear extension by filtering all k! permutations (tiny k only)."""
    k = len(above)
    hi, lo = np.nonzero(above)
    out = []
    for perm in itertools.permutations(range(k)):
        rank = np.empty(k, dtype=int)
        rank[list(perm)] = np.arange(k)
        if (rank[hi] < rank[lo]).all():
            out.append(list(perm))
    return out


def lex_less(a: np.ndarray, b: np.ndarray, ext) -> bool:
    for c in ext:
        if a[c] != b[c]:
            return a[c] < b[c]
    return False


def lex_argmax_rows(V: np.ndarray, ext) -> np.ndarray:
    """Rows equal to the lexicographic max under ``ext`` (successive filtering)."""
    rows = np.arange(len(V))
    for c in ext:
        col = V[rows, c]
        rows = rows[col == col.max()]
    return rows


def ref_lex_max(V: np.ndarray, exts) -> list[int]:
    """Brute force: union over the given extensions of the lex argmax, all copies."""
    U, inv = np.unique(V, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    win = {int(np.lexsort(U[:, list(e)[::-1]].T)[-1]) for e in exts}  # U distinct: one max each
    return [i for i in range(len(V)) if inv[i] in win]


def assert_front_certificate(V, front, above):
    """front is exactly the maximal set: (a) nothing beats a front member,
    (b) every other row is strictly beaten by some front member."""
    F = V[front]
    nonfront = np.setdiff1d(np.arange(len(V)), front)
    for s in range(0, len(V), 1024):
        Y = V[s : s + 1024]
        leq = ref_leq(F, Y, above)
        same = (F[:, None, :] == Y[None, :, :]).all(-1)
        assert not (leq & ~same).any(), "a front member is strictly dominated"
    for s in range(0, len(nonfront), 1024):
        X = V[nonfront[s : s + 1024]]
        leq = ref_leq(X, F, above)
        same = (X[:, None, :] == F[None, :, :]).all(-1)
        assert (leq & ~same).any(axis=1).all(), "a non-front row is not dominated by the front"


def assert_witnesses(V: np.ndarray, res, above: np.ndarray) -> None:
    """Each witness is a linear extension and its row is the lex argmax of V under it."""
    k = V.shape[1]
    assert res.witnesses.shape == (len(res.indices), k)
    hi, lo = np.nonzero(above)
    cache: dict[tuple, set] = {}
    for i, w in zip(res.indices, res.witnesses):
        assert sorted(w.tolist()) == list(range(k)), "witness is not a permutation"
        rank = np.empty(k, dtype=int)
        rank[w] = np.arange(k)
        assert (rank[hi] < rank[lo]).all(), "witness is not a linear extension"
        key = tuple(w.tolist())
        if key not in cache:
            cache[key] = set(lex_argmax_rows(V, w).tolist())
        assert int(i) in cache[key], "row is not the lex argmax under its witness"


def naive_lex_member(x: np.ndarray, F: np.ndarray, above: np.ndarray) -> bool:
    """Lemma 4 written naively: recompute availability and safety from scratch each step,
    natural column order, one metric per step, no counters, no screen, no prefix."""
    k = len(x)
    A = F[(F != x).any(axis=1)]
    G = np.zeros(k, dtype=bool)
    while len(A):
        for m in range(k):
            if G[m] or (above[:, m] & ~G).any():
                continue  # placed or not available
            if (A[:, m] > x[m]).any():
                continue  # not safe
            break
        else:
            return False
        G[m] = True
        A = A[A[:, m] >= x[m]]
    return True
