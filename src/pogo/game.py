"""Finite posetal games: each player ranks joint actions by its own priority poset."""

from __future__ import annotations

import itertools
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from . import core
from .metrics import Metric, as_metrics
from .poset import MetricRef, Poset
from .results import ActionIndex, LexSelection, Selection

__all__ = ["PosetalGame", "IBRResult"]

Mode = Literal["all", "one", "lex"]


@dataclass(frozen=True)
class IBRResult:
    """Outcome of :meth:`PosetalGame.iterated_best_response`.

    ``profile``: final joint action (tuple in player order); ``indices``: its action
    indices; ``converged``: a full round changed nothing (so ``profile`` is a pure Nash
    equilibrium); ``rounds``: rounds played; ``history``: index profiles after each round,
    starting with the initial one.
    """

    profile: tuple[Any, ...]
    indices: tuple[int, ...]
    converged: bool
    rounds: int
    history: list[tuple[int, ...]]


class PosetalGame:
    """A finite N-player game in which every player has a priority poset over its metrics.

    Player ``i``'s metric values form a payoff tensor of shape ``(n_1, ..., n_N, k_i)``.
    Joint action ``x`` is at least as good as ``y`` for player ``i`` iff
    ``y <= x`` in the preorder induced by player ``i``'s poset (see :mod:`pogo.core`).
    Players may have different posets and different metrics.

    Parameters
    ----------
    players:
        Player ids (hashable), in a fixed order; profiles are tuples in this order.
    action_sets:
        Each player's finite action set: a mapping ``{player: actions}`` or a sequence
        aligned with ``players``.
    metrics:
        Either **per player**, a mapping keyed by exactly the player ids (or a sequence
        aligned with ``players``) whose values are metric specs with callables
        ``fn(profile)``; or **shared**, one metric spec used by every player with callables
        ``fn(profile, player)``. ``profile`` is a dict ``{player: action}``. Metrics may be
        minimised with ``Metric(name, fn, maximize=False)``.
    posets:
        A mapping ``{player: Poset}``, a sequence aligned with ``players``, or one Poset
        for everybody. Each player's metric names must equal its poset's names.
    atol:
        Grid tolerance applied to every comparison (see :class:`~pogo.problem.PosetalProblem`).

    Payoff tensors are built lazily on first use by evaluating every joint profile
    (``prod(n_i)`` calls per metric). Use :meth:`from_tensors` to supply them directly.
    """

    def __init__(
        self,
        players: Sequence[Hashable],
        action_sets: Mapping[Hashable, Sequence[Any]] | Sequence[Sequence[Any]],
        metrics: Any,
        posets: Mapping[Hashable, Poset] | Sequence[Poset] | Poset,
        *,
        atol: float = 0.0,
    ) -> None:
        self._init_common(players, action_sets, posets, atol)
        per_player = _per_player(metrics, self._players)
        self._metrics: list[list[Metric]] = []
        for i, p in enumerate(self._players):
            spec = per_player[i] if per_player is not None else metrics
            ms = as_metrics(spec)
            names = [m.name for m in ms]
            poset = self._posets[i]
            if sorted(names) != sorted(poset.names):
                raise ValueError(f"player {p!r}: metric names {sorted(names)} do not match its poset's {poset.names}")
            by_name = {m.name: m for m in ms}
            self._metrics.append([by_name[n] for n in poset.names])
        self._shared = per_player is None
        self._maximize = [np.array([m.maximize for m in ms], dtype=bool) for ms in self._metrics]
        self._payoffs: list[np.ndarray | None] = [None] * self.n_players

    @classmethod
    def from_tensors(
        cls,
        payoffs: Mapping[Hashable, Any] | Sequence[Any],
        posets: Mapping[Hashable, Poset] | Sequence[Poset] | Poset,
        *,
        players: Sequence[Hashable] | None = None,
        action_sets: Mapping[Hashable, Sequence[Any]] | Sequence[Sequence[Any]] | None = None,
        minimize: Mapping[Hashable, Iterable[str]] | None = None,
        atol: float = 0.0,
    ) -> PosetalGame:
        """Fast path from precomputed payoff tensors.

        ``payoffs[i]`` has shape ``(n_1, ..., n_N, k_i)`` with the last axis in player i's
        ``poset.names`` order. ``players`` defaults to the mapping keys (or ``0..N-1``),
        ``action_sets`` to ``range(n_i)``. ``minimize`` maps a player to the metrics that
        are costs.
        """
        if isinstance(payoffs, Mapping):
            players = list(payoffs) if players is None else list(players)
            tensors = [np.asarray(payoffs[p], dtype=np.float64) for p in players]
        else:
            tensors = [np.asarray(t, dtype=np.float64) for t in payoffs]
            players = list(range(len(tensors))) if players is None else list(players)
        if len(tensors) != len(players):
            raise ValueError(f"{len(tensors)} payoff tensors for {len(players)} players")
        shape = tensors[0].shape[:-1]
        if len(shape) != len(players):
            raise ValueError(
                f"payoff tensors must have {len(players)} action axes + 1 metric axis, got {tensors[0].shape}"
            )
        if action_sets is None:
            action_sets = [list(range(n)) for n in shape]
        obj = cls.__new__(cls)
        obj._init_common(players, action_sets, posets, atol)
        obj._metrics = []
        obj._shared = False
        obj._maximize = []
        obj._payoffs = []
        minimize = {} if minimize is None else dict(minimize)
        unknown = set(minimize) - set(obj._players)
        if unknown:
            raise ValueError(f"minimize has unknown players {sorted(map(repr, unknown))}")
        for i, (p, t) in enumerate(zip(obj._players, tensors)):
            poset = obj._posets[i]
            if t.shape != (*obj.shape, poset.k):
                raise ValueError(f"player {p!r}: payoff tensor shape {t.shape}, expected {(*obj.shape, poset.k)}")
            mins = set(minimize.get(p, ()))
            if mins - set(poset.names):
                raise ValueError(f"player {p!r}: unknown metrics in minimize: {sorted(mins - set(poset.names))}")
            mx = np.array([n not in mins for n in poset.names], dtype=bool)
            obj._maximize.append(mx)
            obj._payoffs.append(_orient(t, mx, p))
        return obj

    def _init_common(self, players: Sequence[Hashable], action_sets: Any, posets: Any, atol: float) -> None:
        self._players = tuple(players)
        if not self._players:
            raise ValueError("a game needs at least one player")
        if len(set(self._players)) != len(self._players):
            raise ValueError(f"player ids must be unique, got {self._players}")
        self._pos = {p: i for i, p in enumerate(self._players)}
        if isinstance(action_sets, Mapping):
            missing = set(self._players) - set(action_sets)
            if missing:
                raise ValueError(f"no action set for players {sorted(map(repr, missing))}")
            sets = [list(action_sets[p]) for p in self._players]
        else:
            sets = [list(a) for a in action_sets]
            if len(sets) != len(self._players):
                raise ValueError(f"{len(sets)} action sets for {len(self._players)} players")
        for p, s in zip(self._players, sets):
            if not s:
                raise ValueError(f"player {p!r} has no actions")
        self._actions = [ActionIndex(s) for s in sets]
        if isinstance(posets, Poset):
            self._posets = [posets] * len(self._players)
        elif isinstance(posets, Mapping):
            self._posets = [posets[p] for p in self._players]
        else:
            self._posets = list(posets)
            if len(self._posets) != len(self._players):
                raise ValueError(f"{len(self._posets)} posets for {len(self._players)} players")
        for p, s in zip(self._players, self._posets):
            if not isinstance(s, Poset):
                raise TypeError(f"player {p!r}: poset must be a pogo.Poset")
        if atol < 0:
            raise ValueError("atol must be >= 0")
        self._atol = float(atol)
        self._masks: dict[tuple[int, str], np.ndarray] = {}

    # ------------------------------------------------------------------ properties
    @property
    def players(self) -> tuple[Hashable, ...]:
        return self._players

    @property
    def n_players(self) -> int:
        return len(self._players)

    @property
    def shape(self) -> tuple[int, ...]:
        """Number of actions per player."""
        return tuple(len(a) for a in self._actions)

    def actions(self, player: Hashable) -> list[Any]:
        """Action set of ``player``."""
        return list(self._actions[self._pi(player)].actions)

    def poset(self, player: Hashable) -> Poset:
        return self._posets[self._pi(player)]

    def metric_names(self, player: Hashable) -> tuple[str, ...]:
        return self._posets[self._pi(player)].names

    @property
    def atol(self) -> float:
        return self._atol

    def __repr__(self) -> str:
        return f"PosetalGame(players={list(self._players)!r}, shape={self.shape})"

    # ------------------------------------------------------------------ payoffs
    def payoffs(self, player: Hashable) -> np.ndarray:
        """Player's sign-corrected payoff tensor ``(n_1, ..., n_N, k)``, larger = better,
        columns in ``poset(player).names`` order (read-only; built on first use)."""
        i = self._pi(player)
        t = self._payoffs[i]
        if t is None:
            t = self._build(i)
            self._payoffs[i] = t
        return t

    def metric_values(self, profile: Any, player: Hashable) -> dict[str, float]:
        """Player's metric values (original sign) at a joint action."""
        i = self._pi(player)
        idx = self.profile_indices(profile)
        v = self.payoffs(player)[idx]
        v = np.where(self._maximize[i], v, -v)
        return {n: float(x) for n, x in zip(self._posets[i].names, v)}

    def _build(self, i: int) -> np.ndarray:
        player = self._players[i]
        ms = self._metrics[i]
        out = np.empty((*self.shape, len(ms)), dtype=np.float64)
        for joint in itertools.product(*[range(n) for n in self.shape]):
            prof = {p: self._actions[q].actions[a] for q, (p, a) in enumerate(zip(self._players, joint))}
            for j, m in enumerate(ms):
                out[joint + (j,)] = m(prof, player) if self._shared else m(prof)
        return _orient(out, self._maximize[i], player)

    # ------------------------------------------------------------------ profiles
    def profile_indices(self, profile: Any, *, omit: Hashable | None = None) -> tuple[int, ...]:
        """Joint action -> tuple of action indices (player order).

        ``profile`` is a mapping ``{player: action}`` or a sequence of actions in player
        order. If ``omit`` is a player, that player's entry may be missing (it is then
        reported as 0).
        """
        out = []
        if isinstance(profile, Mapping):
            for q, p in enumerate(self._players):
                if p in profile:
                    out.append(self._actions[q].index(profile[p]))
                elif p == omit:
                    out.append(0)
                else:
                    raise KeyError(f"profile has no action for player {p!r}")
            return tuple(out)
        seq = list(profile)
        if omit is not None and len(seq) == self.n_players - 1:
            seq.insert(self._pi(omit), self._actions[self._pi(omit)].actions[0])
        if len(seq) != self.n_players:
            raise ValueError(f"profile must have {self.n_players} actions, got {len(seq)}")
        return tuple(self._actions[q].index(a) for q, a in enumerate(seq))

    def profile_actions(self, indices: Sequence[int]) -> tuple[Any, ...]:
        """Tuple of action indices -> tuple of actions."""
        return tuple(self._actions[q].actions[int(a)] for q, a in enumerate(indices))

    # ------------------------------------------------------------------ best responses
    def best_response(
        self,
        player: Hashable,
        profile: Any,
        *,
        mode: Mode = "all",
        extension: Sequence[MetricRef] | None = None,
    ) -> Selection:
        """Best responses of ``player`` to the other players' actions in ``profile``.

        ``profile`` may include or omit ``player``'s own action (it is ignored).
        ``mode``: ``"all"`` = all maximal own actions (the standard posetal best response),
        ``"one"`` = one maximal action (lex argmax under ``extension``, smallest index on
        exact ties), ``"lex"`` = LexMax (lex argmax under some linear extension, with
        witnesses).
        """
        i = self._pi(player)
        idx = list(self.profile_indices(profile, omit=player))
        idx[i] = slice(None)  # type: ignore[call-overload]
        rows = self.payoffs(player)[tuple(idx)]
        poset, acts = self._posets[i], self._actions[i]
        if self._atol > 0:
            rows = np.round(rows / self._atol)
        if mode == "all":
            sel = core.all_maximal(rows, poset)
            return Selection(sel, acts.select(sel))
        if mode == "one":
            j = core.one_maximal(rows, poset, extension=extension)
            sel = np.array([j])
            return Selection(sel, acts.select(sel))
        if mode == "lex":
            res = core.all_lex_maximal(rows, poset, extension=extension)
            return LexSelection(res.indices, acts.select(res.indices), res.witnesses, poset.names)
        raise ValueError(f"mode must be 'all', 'one' or 'lex', got {mode!r}")

    def best_response_mask(self, player: Hashable, *, mode: Literal["all", "lex"] = "all") -> np.ndarray:
        """Boolean array of shape :attr:`shape`: is ``player``'s action a best response to the
        others' actions? ``mode="all"`` (maximal, vectorised) or ``"lex"`` (LexMax)."""
        i = self._pi(player)
        key = (i, mode)
        if key not in self._masks:
            if mode == "all":
                m = core.best_response_mask(self.payoffs(player), i, self._posets[i], atol=self._atol)
            elif mode == "lex":
                m = self._lex_mask(i)
            else:
                raise ValueError(f"mode must be 'all' or 'lex', got {mode!r}")
            m.flags.writeable = False
            self._masks[key] = m
        return self._masks[key]

    def _lex_mask(self, i: int) -> np.ndarray:
        t = self.payoffs(self._players[i])
        if self._atol > 0:
            t = np.round(t / self._atol)
        v = np.moveaxis(t, i, -2)
        out = np.zeros(v.shape[:-1], dtype=bool)
        for others in np.ndindex(*v.shape[:-2]):
            out[others][core.all_lex_maximal(v[others], self._posets[i]).indices] = True
        return np.moveaxis(out, -1, i)

    def is_best_response(self, player: Hashable, profile: Any, *, mode: Literal["all", "lex"] = "all") -> bool:
        """Is ``player``'s action in ``profile`` a best response to the others?"""
        return bool(self.best_response_mask(player, mode=mode)[self.profile_indices(profile)])

    # ------------------------------------------------------------------ equilibria
    def nash_mask(self, *, mode: Literal["all", "lex"] = "all") -> np.ndarray:
        """Boolean array of shape :attr:`shape`: pure Nash equilibria (AND of best-response masks)."""
        return np.logical_and.reduce([self.best_response_mask(p, mode=mode) for p in self._players])

    def is_nash(self, profile: Any, *, mode: Literal["all", "lex"] = "all") -> bool:
        """Every player's action is a best response (maximal; or LexMax with ``mode="lex"``)."""
        return all(self.is_best_response(p, profile, mode=mode) for p in self._players)

    def pure_nash_equilibria(self, *, mode: Literal["all", "lex"] = "all") -> list[tuple[Any, ...]]:
        """All pure Nash equilibria as action tuples (player order), sorted by index.

        ``mode="all"``: no player has a strictly better unilateral deviation under its own
        induced preorder. ``mode="lex"``: every player's action is in its LexMax set.
        """
        return [self.profile_actions(j) for j in self.pure_nash_equilibria_indices(mode=mode)]

    def pure_nash_equilibria_indices(self, *, mode: Literal["all", "lex"] = "all") -> list[tuple[int, ...]]:
        """Like :meth:`pure_nash_equilibria`, as index tuples."""
        return [tuple(int(a) for a in j) for j in zip(*np.nonzero(self.nash_mask(mode=mode)))]

    def iterated_best_response(
        self,
        init: Any = None,
        *,
        tie_break: Literal["first", "random"] = "first",
        seed: int | None = None,
        max_rounds: int = 1000,
    ) -> IBRResult:
        """Sequential (round-robin) iterated best response.

        In each round, players move in order; a player keeps its action if it is already a
        best response (all maximal) and otherwise switches to one, chosen by ``tie_break``:
        ``"first"`` = smallest action index, ``"random"`` = uniform with
        ``numpy.random.default_rng(seed)`` over the sorted best-response indices (both
        deterministic given ``seed``). Stops when a round changes nothing (a pure Nash
        equilibrium) or after ``max_rounds`` (``converged=False``; IBR can cycle).
        ``init`` defaults to all-zeros for ``"first"`` and a seeded random profile for
        ``"random"``.
        """
        if tie_break not in ("first", "random"):
            raise ValueError(f"tie_break must be 'first' or 'random', got {tie_break!r}")
        rng = np.random.default_rng(seed)
        if init is None:
            cur = [int(rng.integers(n)) for n in self.shape] if tie_break == "random" else [0] * self.n_players
        else:
            cur = list(self.profile_indices(init))
        history = [tuple(cur)]
        masks = [self.best_response_mask(p) for p in self._players]
        for r in range(1, max_rounds + 1):
            changed = False
            for i in range(self.n_players):
                idx = list(cur)
                idx[i] = slice(None)  # type: ignore[call-overload]
                br = np.flatnonzero(masks[i][tuple(idx)])
                if cur[i] not in br:
                    cur[i] = int(br[0] if tie_break == "first" else rng.choice(br))
                    changed = True
            history.append(tuple(cur))
            if not changed:
                return IBRResult(self.profile_actions(cur), tuple(cur), True, r, history)
        return IBRResult(self.profile_actions(cur), tuple(cur), False, max_rounds, history)

    # ------------------------------------------------------------------ helpers
    def _pi(self, player: Hashable) -> int:
        try:
            return self._pos[player]
        except (KeyError, TypeError):
            raise KeyError(f"unknown player {player!r}; players are {list(self._players)}") from None


def _per_player(metrics: Any, players: tuple[Hashable, ...]) -> list[Any] | None:
    """Per-player metric specs, or None if ``metrics`` is one shared spec."""
    if isinstance(metrics, Mapping):
        if set(metrics) == set(players) and not any(callable(v) for v in metrics.values()):
            return [metrics[p] for p in players]
        return None
    if isinstance(metrics, Sequence) and not isinstance(metrics, str):
        items = list(metrics)
        if len(items) == len(players) and all(not isinstance(it, (Metric, tuple)) and not callable(it) for it in items):
            return items
    return None


def _orient(t: np.ndarray, maximize: np.ndarray, player: Hashable) -> np.ndarray:
    nan = np.argwhere(np.isnan(t))
    if len(nan):
        raise ValueError(f"player {player!r}: payoff is NaN at index {tuple(int(x) for x in nan[0])}")
    out = np.where(maximize, t, -t)
    out.flags.writeable = False
    return out
