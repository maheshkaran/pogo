"""Posetal optimisation: pick a route when safety outranks two incomparable efficiency metrics.

Run: python examples/optimization_quickstart.py
"""

from pogo import Metric, Poset, PosetalProblem

routes = [
    {"name": "coastal", "risk": 0.10, "time_h": 30.0, "fuel_t": 3.0},
    {"name": "direct", "risk": 0.10, "time_h": 25.0, "fuel_t": 9.0},
    {"name": "strait", "risk": 0.50, "time_h": 10.0, "fuel_t": 1.0},
    {"name": "offshore", "risk": 0.10, "time_h": 25.0, "fuel_t": 4.0},
]

metrics = [
    Metric("risk", lambda r: r["risk"], maximize=False),  # costs: smaller is better
    Metric("time", lambda r: r["time_h"], maximize=False),
    Metric("fuel", lambda r: r["fuel_t"], maximize=False),
]

# Relation (lower, higher): risk has priority over time and over fuel; time and fuel are incomparable.
poset = Poset(["risk", "time", "fuel"], [("time", "risk"), ("fuel", "risk")])
problem = PosetalProblem(routes, metrics, poset)


def names(sel):
    return [r["name"] for r in sel]


print("poset:", poset)
print("all maximal (posetal front):", names(problem.all_maximal()))
print("one maximal (lex argmax, default extension", poset.extension, "):", problem.one_maximal().action["name"])
lex = problem.all_lex_maximal()
for r, route in enumerate(lex.actions):
    print(f"LexMax: {route['name']:<9} is the lex optimum under {lex.witness_names(r)}")
print("offshore vs direct:", problem.compare(routes[3], routes[1]).value)
print("coastal vs offshore:", problem.compare(routes[0], routes[3]).value)

# Same problem from a precomputed matrix (columns in poset.names order); actions default to 0..n-1.
fast = PosetalProblem.from_matrix(
    [[r["risk"], r["time_h"], r["fuel_t"]] for r in routes], poset, minimize=["risk", "time", "fuel"]
)
print("matrix fast path, front indices:", fast.all_maximal().indices.tolist())
