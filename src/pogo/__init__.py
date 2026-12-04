"""PoGO: Posetal Games and Optimization.

Exact, vectorised solvers for decisions and finite games in which each decision maker ranks
alternatives by several metrics under a *priority poset* (a partial order of importance
over the metrics) instead of a single scalar objective.

Layers:

* :class:`Poset` -- the priority order over metric names (edge ``(lower, higher)``).
* :class:`PosetalProblem` -- choose among actions: ``one_maximal``, ``all_maximal``,
  ``all_lex_maximal``, ``compare``.
* :class:`PosetalGame` -- N-player finite games: best responses, pure Nash equilibria,
  iterated best response.
* :mod:`pogo.core` -- the array-level engine (and the proofs it relies on).
"""

from . import core
from .core import (
    LexMaxResult,
    all_lex_maximal,
    all_maximal,
    best_response_mask,
    best_response_tensor,
    induced_leq,
    lex_argmax,
    one_maximal,
)
from .game import IBRResult, PosetalGame
from .metrics import Metric, as_metrics
from .poset import Poset
from .problem import PosetalProblem
from .results import Choice, LexSelection, Relation, Selection

__version__ = "0.1.0"

__all__ = [
    "Poset",
    "Metric",
    "as_metrics",
    "PosetalProblem",
    "PosetalGame",
    "IBRResult",
    "Relation",
    "Choice",
    "Selection",
    "LexSelection",
    "LexMaxResult",
    "induced_leq",
    "one_maximal",
    "lex_argmax",
    "all_maximal",
    "all_lex_maximal",
    "best_response_tensor",
    "best_response_mask",
    "core",
    "__version__",
]
