"""Priority posets over named metrics.

Edge direction
--------------
A relation ``(lower, higher)`` means **``higher`` has strictly higher priority than
``lower``**. For example ``Poset(["safety", "rules", "comfort"], [("comfort", "rules"),
("rules", "safety")])`` is the chain safety > rules > comfort. The constructors
:meth:`Poset.chain` and :meth:`Poset.from_levels` take their arguments **highest priority
first**, which is usually easier to read.

A *linear extension* is a total order of all metrics, highest priority first, that
respects every relation. The canonical extension (:attr:`Poset.extension`) is the
lexicographically smallest one by column position: at each step it takes the
left-most metric (in ``names`` order) that has nothing unplaced above it.
"""

from __future__ import annotations

import heapq
from collections.abc import Hashable, Iterable, Iterator, Sequence
from typing import Any

import numpy as np

__all__ = ["Poset"]

MetricRef = str | int


class Poset:
    """A strict partial order of priority over metric names.

    Parameters
    ----------
    names:
        Metric names, unique. Their order fixes the column order of every metric matrix
        used with this poset.
    relations:
        Pairs ``(lower, higher)``: ``higher`` has strictly higher priority. Entries may be
        names or column indices. Pairs ``(a, a)`` are ignored, duplicate pairs are fine,
        and the transitive closure is taken. A cycle raises ``ValueError``.
    extension:
        Optional linear extension (names or indices, highest priority first) to use as
        the default extension instead of the canonical one. It only changes which
        maximal element ``one_maximal`` returns and which witness LexMax reports.
    """

    __slots__ = ("_names", "_index", "_above", "_ext")

    def __init__(
        self,
        names: Iterable[str],
        relations: Iterable[tuple[MetricRef, MetricRef]] = (),
        *,
        extension: Sequence[MetricRef] | None = None,
    ) -> None:
        names = tuple(names)
        for n in names:
            if not isinstance(n, str):
                raise TypeError(f"metric names must be str, got {n!r}")
        if len(set(names)) != len(names):
            raise ValueError(f"metric names must be unique, got {list(names)}")
        self._names: tuple[str, ...] = names
        self._index: dict[str, int] = {n: i for i, n in enumerate(names)}
        k = len(names)
        direct = np.zeros((k, k), dtype=bool)  # direct[hi, lo]
        for pair in relations:
            try:
                lo, hi = pair
            except (TypeError, ValueError):
                raise ValueError(f"relations must be (lower, higher) pairs, got {pair!r}") from None
            lo, hi = self._col(lo), self._col(hi)
            if lo != hi:
                direct[hi, lo] = True
        above = _closure(direct)
        cyc = np.flatnonzero(np.diag(above))
        if cyc.size:
            raise ValueError(f"priority relation has a cycle through {[names[i] for i in cyc]}")
        above.flags.writeable = False
        self._above = above
        self._ext: tuple[int, ...] = _canonical_extension(above)
        if extension is not None:
            self._ext = self._check_extension(extension)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def chain(cls, names: Sequence[str]) -> Poset:
        """Total order, **highest priority first**: ``chain(["a", "b"])`` means a > b."""
        names = list(names)
        return cls(names, [(names[i + 1], names[i]) for i in range(len(names) - 1)])

    @classmethod
    def antichain(cls, names: Iterable[str]) -> Poset:
        """No priorities at all: the induced order is the Pareto order."""
        return cls(names, [])

    @classmethod
    def from_levels(cls, levels: Sequence[Iterable[str]]) -> Poset:
        """Ordinal sum of antichains, **highest level first**.

        Every metric of ``levels[i]`` has priority over every metric of ``levels[j]`` for
        ``i < j``; metrics within a level are incomparable. Example:
        ``from_levels([["collision"], ["rule_a", "rule_b"], ["fuel", "time"]])``.
        """
        lv = [list(level) for level in levels]
        names = [n for level in lv for n in level]
        rel = [(lo, hi) for i in range(len(lv) - 1) for hi in lv[i] for lo in lv[i + 1]]
        return cls(names, rel)

    @classmethod
    def from_graph(cls, graph: Any) -> Poset:
        """From a graph object with ``.nodes`` and ``.edges`` (e.g. a networkx DiGraph).

        Edges point from lower to higher priority. Node order gives the column order.
        """
        return cls([str(n) for n in graph.nodes], [(str(u), str(v)) for u, v in graph.edges])

    @classmethod
    def coerce(cls, obj: Any, names: Sequence[str] | None = None) -> Poset:
        """Return ``obj`` as a :class:`Poset`.

        ``obj`` may be a Poset (reordered to ``names`` if given), or an iterable of
        ``(lower, higher)`` relations (then ``names`` is required).
        """
        if isinstance(obj, Poset):
            return obj if names is None or tuple(names) == obj.names else obj.reorder(names)
        if names is None:
            raise TypeError("names are required to build a Poset from relations")
        if hasattr(obj, "nodes") and hasattr(obj, "edges"):
            return cls.from_graph(obj).reorder(names)
        return cls(names, obj)

    # ------------------------------------------------------------------ basic access
    @property
    def names(self) -> tuple[str, ...]:
        """Metric names in column order."""
        return self._names

    @property
    def k(self) -> int:
        """Number of metrics."""
        return len(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __contains__(self, name: object) -> bool:
        return name in self._index

    def index(self, name: MetricRef) -> int:
        """Column index of a metric (names or indices accepted)."""
        return self._col(name)

    @property
    def above(self) -> np.ndarray:
        """Read-only ``(k, k)`` bool matrix: ``above[i, j]`` iff metric i has strictly higher
        priority than metric j (transitively closed, irreflexive)."""
        return self._above

    def is_higher(self, a: MetricRef, b: MetricRef) -> bool:
        """True iff ``a`` has strictly higher priority than ``b``."""
        return bool(self._above[self._col(a), self._col(b)])

    def comparable(self, a: MetricRef, b: MetricRef) -> bool:
        """True iff ``a == b`` or one has priority over the other."""
        i, j = self._col(a), self._col(b)
        return i == j or bool(self._above[i, j] or self._above[j, i])

    def higher_than(self, a: MetricRef) -> tuple[str, ...]:
        """Metrics with strictly higher priority than ``a``."""
        return tuple(self._names[i] for i in np.flatnonzero(self._above[:, self._col(a)]))

    def lower_than(self, a: MetricRef) -> tuple[str, ...]:
        """Metrics with strictly lower priority than ``a``."""
        return tuple(self._names[i] for i in np.flatnonzero(self._above[self._col(a)]))

    @property
    def top(self) -> tuple[str, ...]:
        """Metrics with nothing above them (the possible first metrics of an extension)."""
        return tuple(self._names[i] for i in np.flatnonzero(~self._above.any(axis=0)))

    @property
    def relations(self) -> list[tuple[str, str]]:
        """All ``(lower, higher)`` pairs of the transitive closure, sorted."""
        hi, lo = np.nonzero(self._above)
        return sorted((self._names[j], self._names[i]) for i, j in zip(hi, lo))

    @property
    def hasse_edges(self) -> list[tuple[str, str]]:
        """Covering relations ``(lower, higher)`` (the transitive reduction), sorted."""
        a = self._above.astype(np.int64)
        cover = self._above & ~((a @ a) > 0)
        hi, lo = np.nonzero(cover)
        return sorted((self._names[j], self._names[i]) for i, j in zip(hi, lo))

    def is_chain(self) -> bool:
        """True iff every pair of metrics is comparable (exactly one linear extension)."""
        k = self.k
        return int(self._above.sum()) == k * (k - 1) // 2

    # ------------------------------------------------------------------ extensions
    @property
    def extension(self) -> tuple[str, ...]:
        """The default linear extension (names, highest priority first)."""
        return tuple(self._names[i] for i in self._ext)

    @property
    def extension_indices(self) -> tuple[int, ...]:
        """The default linear extension as column indices."""
        return self._ext

    def with_extension(self, extension: Sequence[MetricRef]) -> Poset:
        """Same poset, another default linear extension (validated)."""
        out = object.__new__(Poset)
        out._names, out._index, out._above = self._names, self._index, self._above
        out._ext = self._check_extension(extension)
        return out

    def is_linear_extension(self, order: Sequence[MetricRef]) -> bool:
        """True iff ``order`` (highest priority first) is a linear extension."""
        try:
            self._check_extension(order)
        except (ValueError, KeyError, TypeError):
            return False
        return True

    def linear_extensions(self) -> Iterator[tuple[str, ...]]:
        """Iterate over **all** linear extensions (names, highest priority first).

        Generated in lexicographic order of column positions, so the first one is the
        canonical extension. There can be up to ``k!`` of them.
        """
        for ext in self.linear_extension_indices():
            yield tuple(self._names[i] for i in ext)

    def linear_extension_indices(self) -> Iterator[tuple[int, ...]]:
        """Like :meth:`linear_extensions`, as column-index tuples."""
        k = self.k
        n_above = self._above.sum(axis=0).astype(int)  # unplaced metrics above each metric
        below = [np.flatnonzero(self._above[i]) for i in range(k)]
        placed = [False] * k
        seq: list[int] = []

        def rec() -> Iterator[tuple[int, ...]]:
            if len(seq) == k:
                yield tuple(seq)
                return
            for m in range(k):
                if placed[m] or n_above[m]:
                    continue
                placed[m] = True
                seq.append(m)
                n_above[below[m]] -= 1
                yield from rec()
                n_above[below[m]] += 1
                seq.pop()
                placed[m] = False

        yield from rec()

    def count_linear_extensions(self) -> int:
        """Number of linear extensions ``e(P)`` (dynamic programme over placed up-sets;
        exponential in the width of the poset, fine for the usual k <= ~25)."""
        k = self.k
        need = [0] * k  # bitmask of metrics that must be placed before m
        for m in range(k):
            for h in np.flatnonzero(self._above[:, m]):
                need[m] |= 1 << int(h)
        full = (1 << k) - 1
        memo: dict[int, int] = {full: 1}

        def count(mask: int) -> int:
            if mask in memo:
                return memo[mask]
            total = 0
            for m in range(k):
                if not (mask >> m) & 1 and (need[m] & mask) == need[m]:
                    total += count(mask | (1 << m))
            memo[mask] = total
            return total

        return count(0)

    # ------------------------------------------------------------------ transforms
    def reorder(self, names: Sequence[str]) -> Poset:
        """Same order, columns permuted to ``names`` (must be the same set of names)."""
        names = tuple(names)
        if sorted(names) != sorted(self._names):
            raise ValueError(f"cannot reorder {sorted(self._names)} to {sorted(names)}")
        out = Poset(names, self.relations)
        return out.with_extension(self.extension)

    # ------------------------------------------------------------------ dunder
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Poset):
            return NotImplemented
        return self._names == other._names and bool(np.array_equal(self._above, other._above))

    def __hash__(self) -> int:
        return hash((self._names, self._above.tobytes()))

    def __repr__(self) -> str:
        return f"Poset({list(self._names)!r}, {self.hasse_edges!r})"

    # ------------------------------------------------------------------ internals
    def _col(self, x: Hashable) -> int:
        if isinstance(x, str):
            if x not in self._index:
                raise ValueError(f"unknown metric {x!r}; metrics are {list(self._names)}")
            return self._index[x]
        if isinstance(x, (int, np.integer)) and not isinstance(x, bool) and 0 <= int(x) < len(self._names):
            return int(x)
        raise ValueError(f"cannot interpret {x!r} as a metric name or column index")

    def _check_extension(self, extension: Sequence[MetricRef]) -> tuple[int, ...]:
        ext = tuple(self._col(e) for e in extension)
        if sorted(ext) != list(range(self.k)):
            raise ValueError(f"extension must be a permutation of the {self.k} metrics, got {list(extension)!r}")
        rank = np.empty(self.k, dtype=int)
        rank[list(ext)] = np.arange(self.k)
        hi, lo = np.nonzero(self._above)
        if np.any(rank[hi] > rank[lo]):
            raise ValueError("extension is not a linear extension of the priority order")
        return ext


def _closure(direct: np.ndarray) -> np.ndarray:
    """Transitive closure of a boolean adjacency matrix by repeated squaring."""
    r = direct.copy()
    if not r.size:
        return r
    while True:
        ri = r.astype(np.int64)
        nxt = r | ((ri @ ri) > 0)
        if np.array_equal(nxt, r):
            return r
        r = nxt


def _canonical_extension(above: np.ndarray) -> tuple[int, ...]:
    """Lexicographically smallest topological order, highest priority first."""
    k = above.shape[0]
    n_above = above.sum(axis=0).astype(int)
    heap = [m for m in range(k) if n_above[m] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        m = heapq.heappop(heap)
        out.append(m)
        for lo in np.flatnonzero(above[m]):
            n_above[lo] -= 1
            if n_above[lo] == 0:
                heapq.heappush(heap, int(lo))
    return tuple(out)
