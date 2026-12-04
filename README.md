# PoGO: Posetal Games and Optimization

PoGO solves decision problems and finite games in which each decision maker judges
alternatives by **several metrics with a priority order between them**, where that order
may be only *partial*. Safety may outrank every traffic rule, and the rules may outrank
fuel and time, while two rules (or fuel and time) remain incomparable. PoGO provides
exact, vectorised solvers (numpy only) for the maximal elements, lexicographic optima and
pure Nash equilibria that such preferences induce.

```bash
pip install pogo-posetal      # import name: pogo
```

(The distribution name is `pogo-posetal` because `pogo` is taken on PyPI.)

## Posetal preferences in one paragraph

Each metric is a number where larger is better (costs can be declared with
`maximize=False`). A **priority poset** says which metrics outrank which. Alternative `b` is
at least as good as `a` (`a ⪯ b`) if every metric on which `a` is better is *overruled* by a
strictly higher-priority metric on which `b` is better. With no priorities (an antichain)
this is the Pareto order, and with a total order (a chain) it is the lexicographic order.
Anything in between is a *posetal* preference. An alternative is **maximal** if nothing is
strictly better. The set of maximal alternatives is the *posetal front*.

Relations are written `(lower, higher)`: `("comfort", "safety")` means **safety has
priority over comfort**. `Poset.chain` and `Poset.from_levels` take their arguments
highest priority first.

## 30-second quickstart: optimisation

```python
from pogo import Metric, Poset, PosetalProblem

routes = [
    {"name": "coastal", "risk": 0.1, "time": 30, "fuel": 3},
    {"name": "direct", "risk": 0.1, "time": 25, "fuel": 9},
    {"name": "strait", "risk": 0.5, "time": 10, "fuel": 1},
    {"name": "offshore", "risk": 0.1, "time": 25, "fuel": 4},
]
metrics = [
    Metric("risk", lambda r: r["risk"], maximize=False),
    Metric("time", lambda r: r["time"], maximize=False),
    Metric("fuel", lambda r: r["fuel"], maximize=False),
]
# risk outranks time and fuel; time and fuel are incomparable
poset = Poset(["risk", "time", "fuel"], [("time", "risk"), ("fuel", "risk")])
prob = PosetalProblem(routes, metrics, poset)

prob.all_maximal().actions  # posetal front: coastal, offshore
prob.one_maximal().action  # one maximal action in O(n k): offshore
lex = prob.all_lex_maximal()  # lexicographic optima over all priority resolutions
lex.witness_names(0)  # ('risk', 'fuel', 'time'): the extension under which coastal is optimal
prob.compare(routes[3], routes[1])  # Relation.BETTER (offshore dominates direct)

# precomputed values: an (n, k) matrix in poset.names order; actions default to 0..n-1
fast = PosetalProblem.from_matrix(
    [[0.1, 30, 3], [0.1, 25, 9], [0.5, 10, 1], [0.1, 25, 4]], poset, minimize=["risk", "time", "fuel"]
)
fast.all_maximal().indices  # array([0, 3])
```

## 30-second quickstart: games

```python
from pogo import Metric, Poset, PosetalGame

# Two robots pass each other on the left (L) or right (R); different sides risk a collision.
safety = Metric("safety", lambda prof: 0.0 if prof["A"] == prof["B"] else -1.0)
metrics = {
    "A": [safety, Metric("comfort", lambda prof: float(prof["A"] == "L"))],
    "B": [safety, Metric("comfort", lambda prof: float(prof["B"] == "R"))],
}
game = PosetalGame(
    ["A", "B"], {"A": ["L", "R"], "B": ["L", "R"]}, metrics, Poset.chain(["safety", "comfort"])
)  # one poset for all, or {player: Poset}

game.pure_nash_equilibria()  # [('L', 'L'), ('R', 'R')]
game.best_response("A", {"B": "R"}).actions  # ['R']
game.is_nash(("L", "R"))  # False
game.iterated_best_response(init=("L", "R"))  # IBRResult(profile=('R', 'R'), converged=True, ...)
```

With `Poset.chain(["comfort", "safety"])` the only equilibrium is `('L', 'R')`. With
`Poset.antichain(...)` there are three: `('L','L')`, `('L','R')` and `('R','R')`. The poset
alone changes the equilibria. Players may use different posets and different metric sets.
Metrics shared by all players can be given once, with callables `fn(profile, player)`.
Payoff tensors of shape `(n_1, ..., n_N, k_i)` can be passed directly with
`PosetalGame.from_tensors`. See `examples/` for runnable versions, including a posetal
prisoner's dilemma.

## API overview

| Object | What it does |
|---|---|
| `Poset(names, relations)` | priority order; `.chain`, `.antichain`, `.from_levels`, `.from_graph`; closure (`above`), `hasse_edges`, `extension` (canonical linear extension), `linear_extensions()`, `count_linear_extensions()`, `with_extension`, `reorder` |
| `Metric(name, fn, maximize=True)` | a named metric; mappings `{name: fn}` and `(name, fn[, maximize])` tuples also work |
| `PosetalProblem(actions, metrics, poset, atol=0)`, `.from_matrix(values, poset, ...)` | `one_maximal`, `lex_maximal`, `all_maximal`, `all_lex_maximal` (with witness extensions), `compare` → `Relation`, `dominates`, `leq`, `is_maximal` |
| `PosetalGame(players, action_sets, metrics, posets, atol=0)`, `.from_tensors(...)` | `best_response(player, profile, mode="all"/"one"/"lex")`, `best_response_mask`, `is_nash`, `pure_nash_equilibria(mode="all"/"lex")`, `iterated_best_response(tie_break="first"/"random", seed=...)` |
| `pogo.core` | array-level engine: `induced_leq`, `one_maximal`, `lex_argmax`, `all_maximal`, `all_lex_maximal`, `best_response_tensor`, `best_response_mask` |

Results are `Choice(index, action)`, `Selection(indices, actions)` and
`LexSelection(indices, actions, witnesses)`. Indices are sorted positions in the action
list.

## Solution concepts

* **`all_maximal`**: the posetal front, i.e. every action that nothing strictly beats.
* **`one_maximal`**: one maximal action in `O(n k)`, namely the lexicographic argmax under one linear
  extension of the poset.
* **`all_lex_maximal` (LexMax)**: the union, over **all** linear extensions, of the
  lexicographic argmax. These are the actions that are optimal under *some* admissible way of
  resolving the incomparable priorities. Each comes with a witness extension. The three
  concepts nest: one_maximal's class ⊆ LexMax ⊆ all_maximal. On continuous data LexMax is
  often far smaller than the front.

## How it works

The key fact (Lemma 2 in `pogo/core.py`): if `a ⪯ b` in the induced preorder, then
`a ≤ b` lexicographically under **every** linear extension of the priority poset. Hence:

* the lexicographic argmax under any extension is maximal (`one_maximal` in `O(n k)`);
* equivalence classes are exactly identical metric vectors;
* a presorted single pass (sort-filter-skyline with the posetal dominance test) computes
  the whole front exactly;
* LexMax can be decided per candidate by a greedy test (Lemmas 3–4) that never enumerates
  the (up to `k!`) linear extensions.

The module docstring of `pogo.core` contains the full statements and proofs.

## Conventions and gotchas

* **Larger is better** internally. `maximize=False` metrics are negated before comparison.
* **NaN raises** `ValueError` (a NaN compares false both ways and would silently become a
  tie). `±inf` is allowed.
* **`atol > 0` is a grid**: values are rounded to `round(v / atol)` (numpy, half to even)
  and values in the same cell tie. It is deliberately *not* `|a - b| <= atol`, which is
  intransitive and can leave a set with no maximal element.
* `extension` only changes which action `one_maximal` picks and which witnesses LexMax
  reports. The sets returned by `all_maximal` and `all_lex_maximal` never depend on it.

## Development

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/python -m pytest -q                 # full suite
.venv/bin/python -m pytest -q -m "not slow"   # skip the large-n tests
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/python examples/benchmark.py --quick
```

`tools/crosscheck_original.py` checks that the package's results exactly match the
single-file solver it was migrated from. It is a maintainer tool and is not shipped in
the wheel.

## License

MIT © Karan Mahesh
