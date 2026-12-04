"""Posetal games: how a priority poset changes the pure Nash equilibria.

Two robots pass each other on the left (L) or right (R). Passing on different sides risks
a collision (shared ``safety`` metric); A finds left more comfortable, B right.

Run: python examples/game_quickstart.py
"""

from pogo import Metric, Poset, PosetalGame

safety = Metric("safety", lambda prof: 0.0 if prof["A"] == prof["B"] else -1.0)
metrics = {
    "A": [safety, Metric("comfort", lambda prof: float(prof["A"] == "L"))],
    "B": [safety, Metric("comfort", lambda prof: float(prof["B"] == "R"))],
}
actions = {"A": ["L", "R"], "B": ["L", "R"]}

posets = {
    "safety > comfort (both)": Poset.chain(["safety", "comfort"]),
    "comfort > safety (both)": Poset.chain(["comfort", "safety"]),
    "no priority (Pareto)": Poset.antichain(["safety", "comfort"]),
}
for label, poset in posets.items():
    game = PosetalGame(["A", "B"], actions, metrics, poset)
    print(f"{label:<26} pure NE: {game.pure_nash_equilibria()}")

# Players may use different posets: A is careful, B is not.
game = PosetalGame(
    ["A", "B"], actions, metrics, {"A": Poset.chain(["safety", "comfort"]), "B": Poset.chain(["comfort", "safety"])}
)
print("A careful, B selfish       pure NE:", game.pure_nash_equilibria())
print("A's best response to B=R:", game.best_response("A", {"B": "R"}).actions)
ibr = game.iterated_best_response(init=("L", "L"))
print(f"IBR from (L, L): {ibr.profile}, converged={ibr.converged} after {ibr.rounds} rounds, path {ibr.history}")

# A posetal prisoner's dilemma with metrics shared by both players: fn(profile, player).
PD = {("C", "C"): (3, 3), ("C", "D"): (0, 5), ("D", "C"): (5, 0), ("D", "D"): (1, 1)}
players = ["row", "col"]
shared = [
    Metric("payoff", lambda prof, p: PD[prof["row"], prof["col"]][players.index(p)]),
    Metric("violations", lambda prof, p: float(prof[p] == "D"), maximize=False),
]
for label, poset in {
    "payoff > violations": Poset.chain(["payoff", "violations"]),
    "violations > payoff": Poset.chain(["violations", "payoff"]),
}.items():
    pd = PosetalGame(players, [["C", "D"], ["C", "D"]], shared, poset)
    print(f"prisoner's dilemma, {label}: pure NE {pd.pure_nash_equilibria()}")
