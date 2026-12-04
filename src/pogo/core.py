r"""Exact, vectorised optimisation under posetal (priority-poset) preferences.

This is the array-level engine of PoGO. Every function takes a metric matrix ``values``
of shape ``(n, k)`` (one row per alternative, columns in ``poset.names`` order,
**larger value = better**) and a :class:`~pogo.poset.Poset`. The object-level wrappers
:class:`~pogo.problem.PosetalProblem` and :class:`~pogo.game.PosetalGame` build on it.

Setting
-------
A decision maker has ``k`` metrics (larger value = better) and a strict partial order
``>`` of *priority* over them. The induced preorder on rows is

    a <= b  iff  for every metric m with a_m > b_m there is a metric m' > m
                 (strictly higher priority) with a_m' < b_m'.

In words: ``b`` is at least as good as ``a`` if every metric on which ``a`` is better is
"overruled" by a higher-priority metric on which ``b`` is better. A relation ``(u, v)`` of
the poset means **v has higher priority than u**. ``a < b`` means ``a <= b`` and not
``b <= a``; an element is *maximal* if no element is strictly better. With an antichain
(no priorities) this is the Pareto order; with a chain it is the lexicographic order.

Two lemmas (proofs)
-------------------
Let ``D(a, b) = {m : a_m != b_m}``.

**Lemma 1 (maximal-difference form).** ``a <= b`` iff every priority-maximal element of
``D(a, b)`` is a metric where ``b`` wins.
*Proof.* (=>) If ``a`` won at a maximal ``m`` of ``D``, the witness ``m' > m`` with
``a_m' < b_m'`` would lie in ``D`` above ``m``. (<=) If ``a_m > b_m``, then ``m`` is in
``D``; some maximal ``t`` of ``D`` has ``t >= m``. ``t != m`` because ``b`` wins at ``t``,
so ``t > m`` is the witness. []
(The same argument shows the relation is transitive: for ``a <= b <= c`` take a
priority-maximal ``t >= m`` among the metrics where ``a, b`` or ``b, c`` differ; at ``t``
neither ``a`` beats ``b`` nor ``b`` beats ``c``, and not both are ties, so ``c`` wins.)

**Lemma 2 (linear extensions; the efficiency hypothesis).** Let ``L`` be any linear
extension of the priority order (a total order listing metrics highest priority first and
respecting ``>``), and ``>_L`` the lexicographic order on rows with columns in ``L``
order. Then ``a <= b`` implies ``a <=_L b``; hence ``a < b`` implies ``a <_L b``.
*Proof.* If ``a == b`` (as vectors) there is nothing to show. Otherwise let ``m*`` be the
first metric in ``L`` with ``a_m* != b_m*``. If ``a_m* > b_m*``, ``a <= b`` needs a
witness ``m' > m*``, which precedes ``m*`` in ``L`` (L extends ``>``) and has
``a_m' != b_m'`` -- contradicting the choice of ``m*``. So ``b_m* > a_m*``, i.e.
``a <_L b``. For the strict part: ``a < b`` excludes ``a == b`` (equal vectors are
mutually ``<=``), so ``a <=_L b`` with ``a != b`` is ``a <_L b``. []

Consequences used below:

* **One maximal element in O(n k)**: the lexicographic argmax under any ``L`` is maximal
  (if ``y > x*`` then ``y >_L x*``). It is found by successive filtering: keep the rows
  attaining the max of the first metric in ``L``, then of the second, ... (``one_maximal``).
* **Equivalence classes are identical vectors**: ``a <= b <= a`` gives ``a =_L b``, so
  ``a == b``. Among *distinct* vectors, ``<=`` already means ``<``. Duplicates of a maximal
  vector are all maximal (tie handling of a preorder).
* **All maximal elements (sort-filter-skyline)**: sort the distinct vectors
  lexicographically descending under ``L``; a vector can only be dominated by one earlier
  in that order, and if it is dominated at all it is dominated by an earlier *maximal*
  one (follow a chain of strict improvements; it ends at a maximal vector, which is
  earlier still, and ``<`` is transitive). So one pass that tests each candidate against
  the front found so far is exact, and front members are never removed. This is the
  presorting idea of Chomicki, Godfrey, Gryz and Liang, "Skyline with presorting"
  (ICDE 2003), with the Pareto test replaced by the Lemma-1 test. The pass is done in
  blocks: within a block all pairs are compared at once; each new front block then
  eliminates, in one vectorised sweep, every remaining row it dominates.
* **Greatest-element prefix**: if one metric ``g`` has priority above *all* others, every
  maximal row attains ``max_g`` (an argmax row beats any other row at ``g`` and ``g``
  witnesses every metric below). Rows are filtered on ``g``, ``g`` is dropped, and this
  repeats -- e.g. a ``collision > rules > performance`` poset loses its collision level
  this way. For a chain the whole computation is the lexicographic argmax.

The domination test itself (Lemma 1, vectorised over many pairs): with ``lose = a > b``
and ``win = a < b`` (boolean, ``(..., k)``), ``a <= b`` iff ``lose`` has no metric outside
``covered = (win @ Above) > 0`` where ``Above[m', m] = (m' > m)``. Metrics with nothing
above them (``top``) are tested directly; the matrix product only runs over the metrics
that have something above / below.

Lexicographic maxima over all linear extensions (``all_lex_maximal``)
--------------------------------------------------------------------
For a linear extension ``L`` let ``argmax_L(X)`` be the rows whose vector is the
``>_L``-largest (``>_L`` is total on distinct vectors, so this is one vector with all its
copies). ``LexMax(X)`` is the union of ``argmax_L(X)`` over **all** linear extensions. By
Lemma 2 every ``argmax_L`` row is maximal, so ``one_maximal`` (any ``L``) is in LexMax and
LexMax is a subset of ``all_maximal``; both inclusions are usually strict. Example: an
antichain on 2 metrics with rows (1, 0), (0, 1), (0.6, 0.6): all three are maximal, but
(0.6, 0.6) is not the lex argmax under either order. LexMax is computed without
enumerating extensions:

**Lemma 3 (two reductions).** (a) Let ``g_1, ..., g_p`` be the greatest-element prefix
(``g_i`` above every metric except ``g_1..g_{i-1}``; ``p = 0`` is allowed), ``X_p`` the rows
that attain ``max g_1``, then among those ``max g_2``, and so on, and call a metric *top*
if nothing outside the prefix is above it. Let ``U`` be the rows of ``X_p`` that attain,
for at least one top metric, that metric's maximum over ``X_p``. Then
``argmax_L(X) = argmax_L(U)`` for every ``L``, so ``LexMax(X) = LexMax(U)``; and the
maximal rows of ``U`` are exactly the maximal rows of ``X`` that lie in ``U``.
(b) Let ``F`` be the set of distinct maximal vectors of ``U``. A row ``x`` of ``U`` is in
LexMax iff its vector lies in ``F`` and there is a linear extension ``L`` with ``x >_L y``
for every ``y`` in ``F``, ``y != x``.
*Proof.* (a) Every ``L`` starts with ``g_1, ..., g_p`` (each is above all later metrics),
and its next metric ``m0`` is top (a metric above it would precede it). The ``L``-largest
vector of ``X`` therefore lies in ``X_p`` and attains ``max_{X_p}`` of ``m0``, so it and all
its copies lie in ``U``; as ``U`` is a subset of ``X``, it is also the ``L``-largest vector of
``U``. If ``x`` in ``U`` attains the ``X_p``-maximum of top metric ``m`` and ``y > x`` for some
row ``y``, then ``y >_L x`` (Lemma 2) for an ``L = g_1..g_p, m, ...``; since ``x`` attains
the successive prefix maxima, ``y`` ties ``x`` on the prefix (so ``y`` is in ``X_p``) and
``y_m >= x_m``, so ``y`` is in ``U`` too: a row of ``U`` maximal in ``U`` is maximal in ``X``.
(b) (=>) ``x`` in ``argmax_L(U)`` is maximal (Lemma 2), and ``x >=_L`` every row, hence
``x >_L y`` for every other distinct vector. (<=) Take any row ``z`` of ``U``. If ``z == x``
there is nothing to show; if ``z``'s vector is in ``F``, ``z <_L x`` by assumption.
Otherwise ``z`` is not maximal: following strict improvements from ``z`` (finitely many
rows, ``<`` transitive) ends at a maximal row with vector ``y`` in ``F`` and ``z < y``, so
``z <_L y`` by Lemma 2 and ``y <=_L x``, i.e. ``z <_L x``. So ``x`` is the ``L``-largest
vector of ``U``, hence (a) of ``X``. Identical vectors compare equal under every ``L``, so
all copies of ``x`` are in LexMax together, with the same witness. []
(With ``U = X``, (b) is the plain reduction "candidates = ``all_maximal(X)``, competitors =
its distinct vectors"; (a) only removes work.)

**Lemma 4 (greedy membership test).** Fix ``x`` in ``F`` and ``Y = F \ {x}``. The test keeps
a placement sequence with set ``G`` (initially empty) and an *alive* set ``A`` (initially
``Y``). An unplaced metric ``m`` is *available* if every metric strictly above ``m`` is in
``G``, and *safe* if no ``y`` in ``A`` has ``y_m > x_m``. Step: append any available, safe
``m`` and remove from ``A`` every ``y`` with ``y_m < x_m``. Stop with "yes" when ``A`` is
empty and with "no" when ``A`` is nonempty and no metric is available and safe. On "yes",
the *witness* is the sequence followed by the unplaced metrics in a topological order.
Claim: the test says "yes" iff ``x`` is in LexMax, whatever choices it makes, and then
``x`` is the lex argmax under the witness.
Invariants after every step: (I1) the sequence lists every metric after all metrics above
it, so ``G`` is an up-set (only available metrics are placed); (I2) every ``y`` in ``A``
equals ``x`` on ``G`` (when ``m`` is placed, an alive ``y`` has ``y_m <= x_m`` by safety and
survives only if ``y_m = x_m``); (I3) every ``y`` in ``Y \ A`` first differs from ``x``, in
sequence order, at a metric where ``x`` wins (it agreed on all earlier placed metrics by
(I2) and was removed at an ``m`` with ``y_m < x_m``). The test terminates (one metric per
step), and while ``A`` is nonempty some metric is unplaced (if ``G`` held every metric, an
alive ``y`` would equal ``x`` by (I2), but ``F`` has distinct vectors).
*(<=)* On "yes", the witness ``W`` is a linear extension: placed metrics respect priority
by (I1); a tail metric's superiors are placed (earlier) or in the tail (topological
order); a placed metric has no superior in the tail (``G`` is an up-set). By (I3) every
``y`` in ``Y`` first differs from ``x`` in ``W`` within the sequence, at a win for ``x``, so
``x >_W y``; by Lemma 3, ``x`` is in ``argmax_W(X)``.
*(=>)* Let ``L`` be a linear extension with ``x >_L y`` for all ``y`` in ``Y`` (Lemma 3), and
suppose the test stopped with "no" at ``(G, A)``. Some metric is unplaced; let ``m`` be the
first metric of ``L`` not in ``G``. Every metric above ``m`` precedes it in ``L``, so lies in
``G``: ``m`` is available. The prefix of ``L`` before ``m`` is contained in ``G``, so by (I2)
every ``y`` in ``A`` first differs from ``x`` under ``L`` at ``m`` or later; as ``x >_L y``,
``y_m <= x_m``. So ``m`` is safe -- a contradiction. []
The (=>) argument applies at every reachable state, so the choice order never matters:
placing a safe metric only shrinks ``A`` and enlarges ``G``, and availability and safety are
monotone in exactly those directions (an available, safe metric stays so until placed).
In particular all currently available safe metrics can be placed in one round (they are
pairwise incomparable, being simultaneously available).

Implementation shortcuts: a complete top tier can also be peeled when a row attains
all its component maxima. Every extension processes that tier first and retains exactly
the joint winners. After peeling, if each possible first metric has a unique winner,
those winners and their witnesses give LexMax immediately. Otherwise restrict ``X`` to
``U`` (Lemma 3a, O(n k)); the candidates are ``all_maximal(U)``'s rows, deduplicated to
``F`` (Lemma 3b; the greatest-element prefix columns are constant on ``F`` and are
dropped). In the first round every metric with nothing above is available, and safe iff
``x`` attains its column maximum over ``F``; so ``x`` is rejected in O(k) unless it attains
the column maximum of some such metric, the first round places all of them at once, and
the alive set is read off the precomputed set of rows attaining that maximum (the
smallest such set, filtered to the rows tying ``x`` there). Later rounds keep
``blockers[m]`` (alive ``y`` with ``y_m > x_m``) and ``unplaced_above[m]`` (unplaced
metrics strictly above ``m``); a metric is ready when both are 0; each round places every
ready metric, kills the alive rows that ``x`` beats at one of them and subtracts each
killed row's winning metrics from ``blockers``. That is O(|F| k) per candidate (vectorised
over ``F``) and O(|F|^2 k) in total, versus ``e(P)`` extensions (up to ``k!``) for
enumeration.

Tolerance
---------
``atol=0`` (default) compares exactly. ``atol > 0`` first rounds each value to the grid
``round(v / atol)`` (numpy rounding, half to even); values in the same cell are ties.
This keeps the relation a preorder, so every guarantee above still holds for the rounded
values. It is deliberately *not* the pairwise rule ``|a - b| <= atol``, which is
intransitive (and can leave a finite set with no maximal element).

NaN values raise ``ValueError`` (a NaN compares false both ways, which would silently
turn it into a tie with everything). ``+inf`` and ``-inf`` are fine.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from .poset import MetricRef, Poset

__all__ = [
    "LexMaxResult",
    "induced_leq",
    "one_maximal",
    "lex_argmax",
    "all_maximal",
    "all_lex_maximal",
    "best_response_tensor",
    "best_response_mask",
]

# Upper bound on the number of booleans in one broadcast (pairs x metrics) temporary.
_PAIR_BUDGET = 1 << 22


def _with_extension(poset: Poset, extension: Sequence[MetricRef] | None) -> Poset:
    if not isinstance(poset, Poset):
        raise TypeError(f"poset must be a pogo.Poset, got {type(poset).__name__}")
    return poset if extension is None else poset.with_extension(extension)


# ---------------------------------------------------------------------------------------
# Domination kernel
# ---------------------------------------------------------------------------------------
def _matmul01(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Product of 0/1 float32 matrices (exact: counts stay far below 2**24).

    Some BLAS builds (e.g. Accelerate on macOS with numpy 2.x) raise spurious
    floating-point flags on such products; the result is unaffected, so they are muted.
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return a @ b


class _Kernel:
    """Vectorised ``x <= y`` for a fixed ``above`` matrix (columns in working order)."""

    def __init__(self, above: np.ndarray) -> None:
        has_above = above.any(axis=0)
        has_below = above.any(axis=1)
        self.k = above.shape[0]
        self.top = np.flatnonzero(~has_above)  # nothing above: a loss there refutes <=
        self.low = np.flatnonzero(has_above)  # a loss there must be covered by a win above
        self.wit = np.flatnonzero(has_below)  # metrics that can witness something
        self.cover = above[np.ix_(self.wit, self.low)].astype(np.float32)

    def leq(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """``x <= y`` for broadcastable ``(..., k)`` arrays; returns shape ``(...)``."""
        ok = ~(x[..., self.top] > y[..., self.top]).any(axis=-1)
        if self.low.size:
            lose = x[..., self.low] > y[..., self.low]
            win = (x[..., self.wit] < y[..., self.wit]).astype(np.float32)
            covered = _matmul01(win, self.cover) > 0
            ok &= ~(lose & ~covered).any(axis=-1)
        return ok

    def leq_rows(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """``x[p] <= y[p]`` for aligned ``(P, k)`` arrays; skips the matmul where possible."""
        ok = ~(x[:, self.top] > y[:, self.top]).any(axis=1)
        if not self.low.size:
            return ok
        idx = np.flatnonzero(ok)
        if idx.size:
            xs, ys = x[idx], y[idx]
            lose = xs[:, self.low] > ys[:, self.low]
            need = np.flatnonzero(lose.any(axis=1))
            if need.size:
                win = (xs[need][:, self.wit] < ys[need][:, self.wit]).astype(np.float32)
                covered = _matmul01(win, self.cover) > 0
                ok[idx[need]] = ~(lose[need] & ~covered).any(axis=1)
        return ok

    def leq_block(self, c: np.ndarray, f: np.ndarray) -> np.ndarray:
        """``(len(c), len(f))`` matrix of ``c[i] <= f[j]``, chunked to bound memory."""
        out = np.zeros((len(c), len(f)), dtype=bool)
        if not len(f) or not len(c):
            return out
        rows = max(1, _PAIR_BUDGET // (len(f) * self.k))
        for s in range(0, len(c), rows):
            out[s : s + rows] = self._leq_chunk(c[s : s + rows], f)
        return out

    def dominated_by(self, c: np.ndarray, f: np.ndarray) -> np.ndarray:
        """For each row of ``c``: is it ``<=`` some row of ``f``? (rows assumed distinct)."""
        out = np.zeros(len(c), dtype=bool)
        if not len(f) or not len(c):
            return out
        rows = max(1, _PAIR_BUDGET // (len(f) * self.k))
        for s in range(0, len(c), rows):
            out[s : s + rows] = self._leq_chunk(c[s : s + rows], f).any(axis=1)
        return out

    def _leq_chunk(self, cb: np.ndarray, f: np.ndarray) -> np.ndarray:
        # cheap screen on the top-priority metrics over all (c, f) pairs
        ok = ~(cb[:, None, self.top] > f[None, :, self.top]).any(axis=-1)
        if self.low.size:
            ia, ib = np.nonzero(ok)
            if ia.size:
                res = self.leq_rows(cb[ia], f[ib])
                ok[ia, ib] = res
        return ok


# ---------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------
def _validate(values: Any, k: int, atol: float) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != k:
        raise ValueError(f"values must have shape (n, {k}), got {v.shape}")
    if v.shape[0] == 0:
        raise ValueError("empty set of alternatives")
    if v.size and np.isnan(v.min()):
        raise ValueError("values contain NaN (NaN would compare as a tie with everything)")
    if atol < 0:
        raise ValueError("atol must be >= 0")
    return v


def _prepare(values: Any, k: int, atol: float) -> np.ndarray:
    v = _validate(values, k, atol)
    return np.round(v / atol) if atol > 0 else v


# ---------------------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------------------
def induced_leq(x: Any, y: Any, poset: Poset, *, atol: float = 0.0) -> np.ndarray:
    """``x <= y`` in the induced preorder, broadcast over leading axes of ``(..., k)`` arrays.

    ``x <= y`` means ``y`` is at least as good as ``x``. Strict dominance is
    ``induced_leq(x, y) & ~induced_leq(y, x)``.
    """
    poset = _with_extension(poset, None)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape[-1] != poset.k or y.shape[-1] != poset.k:
        raise ValueError(f"last axis must have the {poset.k} metrics, got {x.shape} and {y.shape}")
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("values contain NaN")
    if atol < 0:
        raise ValueError("atol must be >= 0")
    if atol > 0:
        x, y = np.round(x / atol), np.round(y / atol)
    return _Kernel(np.asarray(poset.above)).leq(x, y)


def one_maximal(
    values: Any,
    poset: Poset,
    *,
    atol: float = 0.0,
    extension: Sequence[MetricRef] | None = None,
) -> int:
    """Index of one maximal row: the lexicographic argmax under a linear extension.

    O(n k) time (successive filtering on the highest-priority metric first). Among
    identical best vectors the smallest index is returned. ``extension`` defaults to the
    poset's default extension.
    """
    s = _with_extension(poset, extension)
    v = _validate(values, s.k, atol)
    idx: np.ndarray | None = None
    for c in s.extension_indices:
        col = v[:, c] if idx is None else v[idx, c]
        if atol > 0:
            col = np.round(col / atol)
        hit = np.flatnonzero(col == col.max())
        idx = hit if idx is None else idx[hit]
        if idx.size == 1:
            break
    return 0 if idx is None else int(idx[0])


def lex_argmax(
    values: Any,
    poset: Poset,
    *,
    atol: float = 0.0,
    extension: Sequence[MetricRef] | None = None,
) -> np.ndarray:
    """Sorted indices of **all** rows equal to the lexicographic max under one extension.

    These are the copies of the ``one_maximal`` vector (one equivalence class).
    """
    s = _with_extension(poset, extension)
    v = _prepare(values, s.k, atol)
    rows = np.arange(len(v))
    for c in s.extension_indices:
        col = v[rows, c]
        rows = rows[col == col.max()]
    return rows


def all_maximal(
    values: Any,
    poset: Poset,
    *,
    atol: float = 0.0,
    extension: Sequence[MetricRef] | None = None,
    block: int = 2048,
) -> np.ndarray:
    """Sorted indices of all maximal rows (the posetal front), ties included.

    ``extension`` only changes the internal sort order, never the result. ``block`` is the
    largest block size of the sort-filter pass (memory/speed trade-off).
    """
    s = _with_extension(poset, extension)
    v = _prepare(values, s.k, atol)
    ext = np.asarray(s.extension_indices, dtype=int)
    above = np.asarray(s.above)[np.ix_(ext, ext)]
    rows, start = _filter_layers(v, ext, above)
    if start == s.k or rows.size == 1:
        return rows
    w = v[np.ix_(rows, ext[start:])]
    above = above[start:, start:]

    # sort distinct vectors lexicographically descending under the extension
    perm = np.lexsort((-w[:, ::-1]).T)
    ws = w[perm]
    new = np.empty(len(ws), dtype=bool)
    new[0] = True
    np.any(ws[1:] != ws[:-1], axis=1, out=new[1:])
    group = np.cumsum(new) - 1
    uniq = ws[new]

    width = _top_layer_width(above)
    if 0 < width < uniq.shape[1]:
        # Distinct top-tier vectors decide every comparison when the tier is
        # above all remaining metrics. Equal prefixes are adjacent after lexsort.
        tier = uniq[:, :width]
        if not (tier[1:] == tier[:-1]).all(axis=1).any():
            uniq = tier
            above = above[:width, :width]

    if uniq.shape[1] == 2 and not above.any():
        # In descending lex order a previous distinct row dominates iff its
        # second coordinate is at least as large. Keep strict record highs.
        keep = np.ones(len(uniq), dtype=bool)
        keep[1:] = uniq[1:, 1] > np.maximum.accumulate(uniq[:-1, 1])
    else:
        keep = _sort_filter(uniq, _Kernel(above), block)
    return np.sort(rows[perm[keep[group]]])


def _top_layer_width(above: np.ndarray) -> int:
    """Width of a leading antichain above every remaining metric, or zero."""
    if above[0, 1:].all():
        return 1
    top = ~above.any(axis=0)
    width = int(top.sum())
    return width if top[:width].all() and above[:width, width:].all() else 0


def _filter_layers(v: np.ndarray, ext: np.ndarray, above: np.ndarray) -> tuple[np.ndarray, int]:
    """Peel complete priority layers whose componentwise maximum is attained.

    A row tying every layer maximum dominates any row losing on that layer:
    a strict win covers every metric below, and all previously peeled metrics tie.
    """
    rows = np.arange(len(v))
    start = 0
    while start < len(ext) and len(rows) > 1:
        width = _top_layer_width(above[start:, start:])
        if not width:
            break
        candidates = rows
        for col in ext[start : start + width]:
            values = v[:, col] if len(rows) == len(v) else v[rows, col]
            maximum = values.max()
            hits = values == maximum if candidates is rows else v[candidates, col] == maximum
            candidates = candidates[hits]
            if not len(candidates):
                return rows, start
        rows = candidates
        start += width
    return rows, start


def _sort_filter(u: np.ndarray, kern: _Kernel, block: int) -> np.ndarray:
    """Maximal rows of ``u`` (distinct, sorted so that dominators come first)."""
    keep = np.zeros(len(u), dtype=bool)
    remaining = np.arange(len(u))
    b = 32
    while remaining.size:
        blk, rest = remaining[:b], remaining[b:]
        # rows of blk are not dominated by the front so far; compare within the block
        cb = u[blk]
        dominated = np.tril(kern.leq_block(cb, cb), k=-1).any(axis=1)  # by an earlier block row
        new_front = blk[~dominated]
        keep[new_front] = True
        if rest.size:
            rest = rest[~kern.dominated_by(u[rest], u[new_front])]
        remaining = rest
        b = min(2 * b, block)
    return keep


class LexMaxResult(NamedTuple):
    """Result of :func:`all_lex_maximal`.

    ``indices``: sorted row indices of LexMax (ties included). ``witnesses``: int array of
    shape ``(len(indices), k)``; row ``r`` is a linear extension (column indices, highest
    priority first) under which row ``indices[r]`` is the lexicographic argmax.
    """

    indices: np.ndarray
    witnesses: np.ndarray


def all_lex_maximal(
    values: Any,
    poset: Poset,
    *,
    atol: float = 0.0,
    extension: Sequence[MetricRef] | None = None,
    block: int = 2048,
) -> LexMaxResult:
    """Rows that are the lexicographic argmax under *some* linear extension (LexMax).

    Union over all linear extensions of the priority order of the lex argmax (all copies),
    computed with the greedy membership test of Lemma 4 on the distinct maximal vectors
    of the rows attaining some top metric's maximum (Lemma 3), O(n k + all_maximal(U) +
    |F|^2 k) for |F| such vectors. ``extension`` only changes which witness is reported,
    never the set.
    """
    s = _with_extension(poset, extension)
    v = _prepare(values, s.k, atol)
    ext = np.asarray(s.extension_indices, dtype=int)
    above = np.asarray(s.above)[np.ix_(ext, ext)]
    # Lemma 3a: greatest-element prefix filter, then rows attaining some top column max
    rows, p = _filter_layers(v, ext, above)
    if p == s.k or len(rows) == 1:
        return LexMaxResult(rows, np.tile(ext, (len(rows), 1)))
    top_cols = ext[p:][~above[p:, p:].any(axis=0)]
    included = np.zeros(len(rows), dtype=bool)
    single_winners = []
    for col in top_cols:
        values = v[:, col] if len(rows) == len(v) else v[rows, col]
        hit = np.flatnonzero(values == values.max())
        included[hit] = True
        if len(hit) == 1:
            single_winners.append(hit[0])
    if len(single_winners) == len(top_cols):
        # Choosing the first metric after the prefix already decides each winner.
        unique, first = np.unique(single_winners, return_index=True)
        witnesses = np.tile(ext, (len(unique), 1))
        for witness, col in zip(witnesses, top_cols[first]):
            witness[p] = col
            witness[p + 1 :] = ext[p:][ext[p:] != col]
        return LexMaxResult(rows[unique], witnesses)
    U = rows[included]
    front = U[all_maximal(v[U], s, block=block)]  # v is already on the atol grid
    w = v[front][:, ext[p:]]
    if len(front) == 1:
        return LexMaxResult(front, np.tile(ext, (len(front), 1)))

    # distinct front vectors F; gid maps each front row to its vector
    perm = np.lexsort(w.T[::-1])
    ws = w[perm]
    new = np.empty(len(ws), dtype=bool)
    new[0] = True
    np.any(ws[1:] != ws[:-1], axis=1, out=new[1:])
    gid = np.empty(len(w), dtype=int)
    gid[perm] = np.cumsum(new) - 1
    F = ws[new]
    if len(F) == 1:
        return LexMaxResult(front, np.tile(ext, (len(front), 1)))

    aw = above[p:, p:]
    top = np.flatnonzero(~aw.any(axis=0))  # nothing above: available in the first round
    colmax = F[:, top].max(axis=0)
    at_max = F[:, top] == colmax  # (|F|, |top|)
    tsets = [np.flatnonzero(at_max[:, j]) for j in range(len(top))]
    tsize = np.array([len(t) for t in tsets])
    n_above = aw.sum(axis=0)
    ok = np.zeros(len(F), dtype=bool)
    wit = np.zeros((len(F), s.k), dtype=int)
    wit[:, :p] = ext[:p]
    for c in np.flatnonzero(at_max.any(axis=1)):  # screen: x must attain some top column max
        order_w = _lex_order(F, c, top, at_max[c], tsets, tsize, aw, n_above)
        if order_w is not None:
            ok[c] = True
            wit[c, p:] = ext[p:][order_w]
    take = ok[gid]
    return LexMaxResult(front[take], wit[gid[take]])


def _lex_order(F, c, top, x_at_max, tsets, tsize, aw, n_above) -> np.ndarray | None:
    """Lemma 4 for ``x = F[c]`` against ``F``: the witness in working order, or None."""
    x = F[c]
    kw = F.shape[1]
    r1 = top[x_at_max]  # round 1: every top metric where x attains the column max
    js = np.flatnonzero(x_at_max)
    base = tsets[js[np.argmin(tsize[js])]]  # alive rows lie in every such argmax set
    Y = F[base]
    Y = Y[(Y[:, r1] == x[r1]).all(axis=1) & (Y != x).any(axis=1)]
    placed = np.zeros(kw, dtype=bool)
    placed[r1] = True
    seq = [r1]
    if len(Y):
        gt = Y > x  # y beats x at m: blocks m
        lt = Y < x  # x beats y at m: placing m kills y
        blockers = gt.sum(axis=0)
        unplaced_above = n_above - aw[r1].sum(axis=0)
        alive = np.ones(len(Y), dtype=bool)
        while True:
            ready = np.flatnonzero(~placed & (blockers == 0) & (unplaced_above == 0))
            if not ready.size:
                return None
            placed[ready] = True
            seq.append(ready)
            unplaced_above -= aw[ready].sum(axis=0)
            kill = alive & lt[:, ready].any(axis=1)
            if kill.any():
                alive &= ~kill
                if not alive.any():
                    break
                blockers -= gt[kill].sum(axis=0)
    seq.append(np.flatnonzero(~placed))  # rest in working (= extension, topological) order
    return np.concatenate(seq)


# ---------------------------------------------------------------------------------------
# Best responses on payoff tensors
# ---------------------------------------------------------------------------------------
def best_response_tensor(
    payoffs: Any,
    axis: int,
    profile: Sequence[int],
    poset: Poset,
    *,
    atol: float = 0.0,
) -> np.ndarray:
    """Best-response (maximal) action indices for the player on ``axis`` of a payoff tensor.

    ``payoffs`` has shape ``(*n_actions, k)`` and holds this player's metric values (larger
    = better) for every joint profile. ``profile`` gives the other players' action indices,
    either as a full joint index (the entry at ``axis`` is ignored) or with that entry
    omitted.
    """
    p = np.asarray(payoffs)
    nd = p.ndim - 1
    prof: list[Any] = list(profile)
    if len(prof) == nd - 1:
        prof.insert(axis, 0)
    if len(prof) != nd:
        raise ValueError(f"profile must have {nd} or {nd - 1} entries, got {len(profile)}")
    prof[axis] = slice(None)
    return all_maximal(p[tuple(prof)], poset, atol=atol)


def best_response_mask(payoffs: Any, axis: int, poset: Poset, *, atol: float = 0.0) -> np.ndarray:
    """Boolean ``(*n_actions)`` mask: is the own action (on ``axis``) a best response?

    Vectorised over all profiles of the other players (pairwise over own actions, which is
    the right trade-off for the small per-player action sets of a game). AND the masks of
    all players to get the pure Nash equilibria.
    """
    s = _with_extension(poset, None)
    p = np.asarray(payoffs, dtype=np.float64)
    if p.shape[-1] != s.k:
        raise ValueError(f"last axis must have the {s.k} metrics, got {p.shape}")
    if not -(p.ndim - 1) <= axis < p.ndim - 1:
        raise ValueError(f"axis {axis} out of range for {p.ndim - 1} players")
    axis = axis % (p.ndim - 1)
    if np.isnan(p).any():
        raise ValueError("payoffs contain NaN")
    if atol < 0:
        raise ValueError("atol must be >= 0")
    if atol > 0:
        p = np.round(p / atol)
    p = p + 0.0
    sizes = p.shape[:-1]
    v = np.moveaxis(p, axis, -2)  # (*others, n, k)
    other_shape = v.shape[:-2]
    n = v.shape[-2]
    v = v.reshape(-1, n, s.k)
    kern = _Kernel(np.asarray(s.above))
    out = np.empty((len(v), n), dtype=bool)
    step = max(1, _PAIR_BUDGET // max(1, n * n * s.k))
    for a in range(0, len(v), step):
        vb = v[a : a + step]
        leq = kern.leq(vb[:, :, None, :], vb[:, None, :, :])  # leq[p, x, y]: x <= y
        strictly_worse = leq & ~np.swapaxes(leq, -1, -2)
        out[a : a + step] = ~strictly_worse.any(axis=-1)
    out = out.reshape(*other_shape, n)
    mask = np.moveaxis(out, -1, axis)
    assert mask.shape == sizes
    return mask
