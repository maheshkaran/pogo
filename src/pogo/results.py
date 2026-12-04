"""Result containers shared by the problem and game layers."""

from __future__ import annotations

import enum
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Relation", "Choice", "Selection", "LexSelection", "ActionIndex"]


class Relation(enum.Enum):
    """How alternative ``a`` relates to ``b`` under the induced preorder (``compare(a, b)``)."""

    BETTER = "better"  # b < a: a strictly dominates b
    WORSE = "worse"  # a < b
    EQUIVALENT = "equivalent"  # a <= b and b <= a (identical metric vectors)
    INCOMPARABLE = "incomparable"


@dataclass(frozen=True)
class Choice:
    """A single alternative: its ``index`` and the ``action`` object."""

    index: int
    action: Any


@dataclass(frozen=True)
class Selection:
    """A set of alternatives: sorted ``indices`` and the matching ``actions``."""

    indices: np.ndarray
    actions: list[Any]

    def __len__(self) -> int:
        return len(self.actions)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.actions)

    def __contains__(self, action: object) -> bool:
        return any(a is action for a in self.actions) or any(_safe_eq(a, action) for a in self.actions)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(indices={self.indices.tolist()}, actions={self.actions!r})"


@dataclass(frozen=True, repr=False)
class LexSelection(Selection):
    """LexMax result. ``witnesses[r]`` is a linear extension (column indices, highest priority
    first) under which ``actions[r]`` is the lexicographic argmax."""

    witnesses: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=int))
    metric_names: tuple[str, ...] = ()

    def __repr__(self) -> str:
        wit = [list(self.witness_names(r)) for r in range(len(self.actions))]
        return f"LexSelection(indices={self.indices.tolist()}, actions={self.actions!r}, witnesses={wit!r})"

    def witness_names(self, r: int) -> tuple[str, ...]:
        """The ``r``-th witness extension as metric names."""
        return tuple(self.metric_names[i] for i in self.witnesses[r])


def _safe_eq(a: Any, b: Any) -> bool:
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return bool(np.array_equal(a, b))
        return bool(a == b)
    except Exception:
        return False


class ActionIndex:
    """Maps arbitrary action objects to their positions (hashable fast path, then identity,
    then equality)."""

    def __init__(self, actions: Sequence[Any]) -> None:
        self.actions = list(actions)
        self._map: dict[Any, int] = {}
        for i, a in enumerate(self.actions):
            try:
                self._map.setdefault(a, i)
            except TypeError:
                pass

    def __len__(self) -> int:
        return len(self.actions)

    def index(self, action: Any) -> int:
        try:
            if action in self._map:
                return self._map[action]
        except TypeError:
            pass
        for i, a in enumerate(self.actions):
            if a is action:
                return i
        for i, a in enumerate(self.actions):
            if _safe_eq(a, action):
                return i
        raise KeyError(f"unknown action {action!r}")

    def select(self, indices: np.ndarray) -> list[Any]:
        return [self.actions[int(i)] for i in indices]
