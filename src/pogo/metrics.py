"""User-defined metrics.

A :class:`Metric` is a named callable plus a sign convention. PoGO's internal convention is
**larger value = better**; a metric with ``maximize=False`` (a cost) is negated before any
comparison, so users can write costs as costs.

What the callable receives depends on where it is used:

* :class:`~pogo.problem.PosetalProblem`: ``fn(action)``.
* :class:`~pogo.game.PosetalGame` with per-player metrics: ``fn(profile)``, where
  ``profile`` is a dict ``{player: action}`` for the joint action being evaluated.
* :class:`~pogo.game.PosetalGame` with metrics shared by all players: ``fn(profile, player)``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["Metric", "as_metrics"]


@dataclass(frozen=True)
class Metric:
    """A named metric.

    Parameters
    ----------
    name:
        Unique name; it must match a name of the priority :class:`~pogo.poset.Poset`.
    fn:
        Callable returning a real number (see the module docstring for its arguments).
    maximize:
        ``True`` (default) if larger values are better, ``False`` for costs.
    """

    name: str
    fn: Callable[..., float]
    maximize: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"metric name must be str, got {self.name!r}")
        if not callable(self.fn):
            raise TypeError(f"metric {self.name!r}: fn must be callable")

    def __call__(self, *args: Any) -> float:
        return float(self.fn(*args))


MetricsSpec = Iterable[Metric] | Mapping[str, Callable[..., float]] | Iterable[tuple]


def as_metrics(spec: Any) -> list[Metric]:
    """Normalise a metrics specification to a list of :class:`Metric`.

    Accepted forms: an iterable of ``Metric``; a mapping ``{name: fn}`` (all maximised);
    an iterable of ``(name, fn)`` or ``(name, fn, maximize)`` tuples, or a mix.
    """
    if isinstance(spec, Metric):
        items: list[Any] = [spec]
    elif isinstance(spec, Mapping):
        items = [Metric(str(name), fn) for name, fn in spec.items()]
    else:
        items = list(spec)
    out = []
    for it in items:
        if isinstance(it, Metric):
            out.append(it)
        elif isinstance(it, tuple) and len(it) in (2, 3):
            out.append(Metric(*it))
        else:
            raise TypeError(f"cannot interpret {it!r} as a metric; use Metric(name, fn, maximize=True)")
    names = [m.name for m in out]
    if len(set(names)) != len(names):
        raise ValueError(f"metric names must be unique, got {names}")
    return out
