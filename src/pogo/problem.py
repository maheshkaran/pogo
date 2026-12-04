"""Posetal optimisation over a finite set of alternatives."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from . import core
from .metrics import as_metrics
from .poset import MetricRef, Poset
from .results import ActionIndex, Choice, LexSelection, Relation, Selection

__all__ = ["PosetalProblem"]


class PosetalProblem:
    """Choose among finitely many actions under a priority poset over metrics.

    Parameters
    ----------
    actions:
        Any Python objects (hashable or not). Results return them together with their
        positions in this sequence.
    metrics:
        Metric specification (see :func:`pogo.metrics.as_metrics`); each callable gets
        ``fn(action)``. The metric names must be exactly the names of ``poset``.
    poset:
        A :class:`~pogo.poset.Poset`, or an iterable of ``(lower, higher)`` relations over
        the metric names (then the column order is the order of ``metrics``).
    atol:
        ``0`` compares exactly. ``atol > 0`` rounds every (sign-corrected) value to the grid
        ``round(v / atol)`` first, so values in one grid cell tie. This is not the pairwise
        rule ``|a - b| <= atol``, which is intransitive.

    Use :meth:`from_matrix` when the metric values are already computed.

    Example
    -------
    >>> from pogo import Metric, Poset, PosetalProblem
    >>> routes = [{"risk": 0.1, "time": 30}, {"risk": 0.1, "time": 25}, {"risk": 0.5, "time": 10}]
    >>> prob = PosetalProblem(
    ...     routes,
    ...     [Metric("risk", lambda r: r["risk"], maximize=False), Metric("time", lambda r: r["time"], maximize=False)],
    ...     Poset.chain(["risk", "time"]),
    ... )
    >>> prob.all_maximal().indices.tolist()
    [1]
    """

    def __init__(self, actions: Iterable[Any], metrics: Any, poset: Poset | Iterable, *, atol: float = 0.0) -> None:
        actions = list(actions)
        ms = as_metrics(metrics)
        names = [m.name for m in ms]
        poset = Poset.coerce(poset, None if isinstance(poset, Poset) else names)
        if sorted(names) != sorted(poset.names):
            raise ValueError(f"metric names {sorted(names)} do not match the poset's {sorted(poset.names)}")
        by_name = {m.name: m for m in ms}
        ordered = [by_name[n] for n in poset.names]
        raw = np.empty((len(actions), poset.k), dtype=np.float64)
        for i, a in enumerate(actions):
            for j, m in enumerate(ordered):
                raw[i, j] = m(a)
        maximize = np.array([m.maximize for m in ordered], dtype=bool)
        self._setup(actions, raw, poset, maximize, atol)

    @classmethod
    def from_matrix(
        cls,
        values: Any,
        poset: Poset,
        *,
        actions: Sequence[Any] | None = None,
        metric_names: Sequence[str] | None = None,
        minimize: Iterable[str] = (),
        atol: float = 0.0,
    ) -> PosetalProblem:
        """Fast path from a precomputed ``(n, k)`` matrix.

        Columns are in ``poset.names`` order unless ``metric_names`` labels them. Metrics
        listed in ``minimize`` are costs (smaller is better). ``actions`` defaults to
        ``range(n)``, so actions and indices coincide.
        """
        if not isinstance(poset, Poset):
            raise TypeError("poset must be a pogo.Poset")
        v = np.asarray(values, dtype=np.float64)
        if v.ndim != 2:
            raise ValueError(f"values must be a 2-D (n, k) array, got shape {v.shape}")
        if metric_names is not None:
            metric_names = list(metric_names)
            if sorted(metric_names) != sorted(poset.names) or len(metric_names) != v.shape[1]:
                raise ValueError(f"metric_names {metric_names} do not match the poset's {list(poset.names)}")
            col = {n: j for j, n in enumerate(metric_names)}
            v = v[:, [col[n] for n in poset.names]]
        minimize = set(minimize)
        unknown = minimize - set(poset.names)
        if unknown:
            raise ValueError(f"unknown metrics in minimize: {sorted(unknown)}")
        maximize = np.array([n not in minimize for n in poset.names], dtype=bool)
        acts = list(range(v.shape[0])) if actions is None else list(actions)
        if len(acts) != v.shape[0]:
            raise ValueError(f"{len(acts)} actions for {v.shape[0]} rows")
        obj = cls.__new__(cls)
        obj._setup(acts, v, poset, maximize, atol)
        return obj

    def _setup(self, actions: list[Any], raw: np.ndarray, poset: Poset, maximize: np.ndarray, atol: float) -> None:
        if raw.shape != (len(actions), poset.k):
            raise ValueError(f"values must have shape ({len(actions)}, {poset.k}), got {raw.shape}")
        if not len(actions):
            raise ValueError("empty set of actions")
        if atol < 0:
            raise ValueError("atol must be >= 0")
        nan = np.argwhere(np.isnan(raw))
        if len(nan):
            i, j = nan[0]
            raise ValueError(f"metric {poset.names[j]!r} is NaN for action {actions[i]!r} (index {i})")
        self._index = ActionIndex(actions)
        self._poset = poset
        self._atol = float(atol)
        raw = raw.copy()
        raw.flags.writeable = False
        self._raw = raw
        values = np.where(maximize, raw, -raw)
        values.flags.writeable = False
        self._values = values
        self._maximize = maximize
        self._grid = np.round(values / atol) if atol > 0 else values

    # ------------------------------------------------------------------ properties
    @property
    def actions(self) -> list[Any]:
        return list(self._index.actions)

    @property
    def poset(self) -> Poset:
        return self._poset

    @property
    def metric_names(self) -> tuple[str, ...]:
        return self._poset.names

    @property
    def atol(self) -> float:
        return self._atol

    @property
    def raw_values(self) -> np.ndarray:
        """``(n, k)`` metric values as the metrics returned them (read-only)."""
        return self._raw

    @property
    def values(self) -> np.ndarray:
        """``(n, k)`` sign-corrected values, larger = better (read-only), before ``atol``."""
        return self._values

    @property
    def n_actions(self) -> int:
        return len(self._index)

    def __len__(self) -> int:
        return len(self._index)

    def index(self, action: Any) -> int:
        """Position of ``action`` in :attr:`actions`."""
        return self._index.index(action)

    def __repr__(self) -> str:
        return f"PosetalProblem(n_actions={self.n_actions}, poset={self._poset!r}, atol={self._atol})"

    # ------------------------------------------------------------------ comparisons
    def leq(self, a: Any, b: Any) -> bool:
        """``a <= b``: ``b`` is at least as good as ``a`` under the induced preorder."""
        i, j = self.index(a), self.index(b)
        return bool(core.induced_leq(self._grid[i], self._grid[j], self._poset))

    def dominates(self, a: Any, b: Any) -> bool:
        """``a`` is strictly better than ``b`` (``b < a``)."""
        return self.compare(a, b) is Relation.BETTER

    def compare(self, a: Any, b: Any) -> Relation:
        """Relation of ``a`` to ``b``: BETTER, WORSE, EQUIVALENT or INCOMPARABLE."""
        i, j = self.index(a), self.index(b)
        x, y = self._grid[i], self._grid[j]
        ab = bool(core.induced_leq(x, y, self._poset))
        ba = bool(core.induced_leq(y, x, self._poset))
        if ab and ba:
            return Relation.EQUIVALENT
        if ab:
            return Relation.WORSE
        if ba:
            return Relation.BETTER
        return Relation.INCOMPARABLE

    def is_maximal(self, a: Any) -> bool:
        """No action is strictly better than ``a``."""
        x = self._grid[self.index(a)]
        le = core.induced_leq(x[None, :], self._grid, self._poset)
        ge = core.induced_leq(self._grid, x[None, :], self._poset)
        return not bool((le & ~ge).any())

    # ------------------------------------------------------------------ solvers
    def one_maximal(self, extension: Sequence[MetricRef] | None = None) -> Choice:
        """One maximal action in O(n k): the lexicographic argmax under ``extension``
        (default: the poset's default extension); the first index among exact ties."""
        i = core.one_maximal(self._grid, self._poset, extension=extension)
        return Choice(i, self._index.actions[i])

    def lex_maximal(self, extension: Sequence[MetricRef] | None = None) -> Selection:
        """All actions that are the lexicographic argmax under one extension (all copies)."""
        idx = core.lex_argmax(self._grid, self._poset, extension=extension)
        return Selection(idx, self._index.select(idx))

    def all_maximal(self, *, block: int = 2048) -> Selection:
        """All maximal actions (the posetal front), ties included."""
        idx = core.all_maximal(self._grid, self._poset, block=block)
        return Selection(idx, self._index.select(idx))

    def all_lex_maximal(self, extension: Sequence[MetricRef] | None = None, *, block: int = 2048) -> LexSelection:
        """LexMax: actions that are the lexicographic argmax under *some* linear extension,
        each with a witness extension. ``extension`` only changes the reported witnesses."""
        res = core.all_lex_maximal(self._grid, self._poset, extension=extension, block=block)
        return LexSelection(res.indices, self._index.select(res.indices), res.witnesses, self._poset.names)
