from __future__ import annotations

import itertools

import numpy as np
import pytest
from helpers import all_extensions, diamond, random_dag, ref_front_pairwise, ref_lex_max, safety_rules

from pogo import IBRResult, LexSelection, Metric, Poset, PosetalGame

# ---------------------------------------------------------------------------------------
# Hand-built games with known equilibria
# ---------------------------------------------------------------------------------------
PD = {("C", "C"): (3, 3), ("C", "D"): (0, 5), ("D", "C"): (5, 0), ("D", "D"): (1, 1)}


def prisoners_dilemma(poset: Poset) -> PosetalGame:
    """Shared metrics fn(profile, player): payoff (PD) and legality (defecting breaks a rule)."""
    players = ["row", "col"]
    metrics = [
        Metric("payoff", lambda prof, p: PD[prof["row"], prof["col"]][players.index(p)]),
        Metric("violations", lambda prof, p: float(prof[p] == "D"), maximize=False),
    ]
    return PosetalGame(players, {"row": ["C", "D"], "col": ["C", "D"]}, metrics, poset)


def test_posetal_prisoners_dilemma():
    payoff_only = Poset(["payoff", "violations"], [("violations", "payoff")])
    assert prisoners_dilemma(payoff_only).pure_nash_equilibria() == [("D", "D")]
    legal_first = Poset.chain(["violations", "payoff"])
    g = prisoners_dilemma(legal_first)
    assert g.pure_nash_equilibria() == [("C", "C")]
    assert g.is_nash(("C", "C")) and not g.is_nash({"row": "D", "col": "D"})
    assert g.metric_values(("C", "D"), "col") == {"violations": 1.0, "payoff": 5.0}
    # no priority between legality and payoff: every unilateral deviation trades one for the other
    both = Poset.antichain(["payoff", "violations"])
    assert prisoners_dilemma(both).pure_nash_equilibria() == [("C", "C"), ("C", "D"), ("D", "C"), ("D", "D")]


def passing_game(poset_a: Poset, poset_b: Poset) -> PosetalGame:
    """Two robots pass each other on the left (L) or right (R); different sides -> collision risk.
    A prefers left, B prefers right. Per-player metrics fn(profile)."""
    safety = Metric("safety", lambda prof: 0.0 if prof["A"] == prof["B"] else -1.0)
    return PosetalGame(
        ["A", "B"],
        [["L", "R"], ["L", "R"]],
        {
            "A": [safety, Metric("comfort", lambda prof: float(prof["A"] == "L"))],
            "B": [safety, Metric("comfort", lambda prof: float(prof["B"] == "R"))],
        },
        {"A": poset_a, "B": poset_b},
    )


def test_passing_game_equilibria_depend_on_the_poset():
    safety_first = Poset.chain(["safety", "comfort"])
    comfort_first = Poset.chain(["comfort", "safety"])
    neither = Poset.antichain(["safety", "comfort"])
    assert passing_game(safety_first, safety_first).pure_nash_equilibria() == [("L", "L"), ("R", "R")]
    assert passing_game(comfort_first, comfort_first).pure_nash_equilibria() == [("L", "R")]
    assert passing_game(neither, neither).pure_nash_equilibria() == [("L", "L"), ("L", "R"), ("R", "R")]
    # mixed: A careful, B selfish -> A yields to B's preferred side
    assert passing_game(safety_first, comfort_first).pure_nash_equilibria() == [("R", "R")]
    g = passing_game(safety_first, safety_first)
    assert g.best_response("A", {"B": "R"}).actions == ["R"]
    assert g.best_response("A", ("L", "R")).actions == ["R"]  # own entry ignored
    assert g.best_response("B", ["L"]).actions == ["L"]  # others only
    assert g.pure_nash_equilibria_indices() == [(0, 0), (1, 1)]


def test_iterated_best_response():
    safety_first = Poset.chain(["safety", "comfort"])
    g = passing_game(safety_first, safety_first)
    r = g.iterated_best_response(init=("L", "R"))
    assert isinstance(r, IBRResult)
    assert r.converged and r.profile == ("R", "R") and r.indices == (1, 1)
    assert r.history == [(0, 1), (1, 1), (1, 1)] and r.rounds == 2
    assert g.is_nash(r.profile)
    # deterministic default start (all first actions) is already an equilibrium
    r0 = g.iterated_best_response()
    assert r0.converged and r0.profile == ("L", "L") and r0.rounds == 1
    # seeded random tie-breaking is reproducible
    a = g.iterated_best_response(tie_break="random", seed=3)
    b = g.iterated_best_response(tie_break="random", seed=3)
    assert a == b and a.converged and g.is_nash(a.profile)
    with pytest.raises(ValueError):
        g.iterated_best_response(tie_break="best")  # type: ignore[arg-type]


def test_ibr_reports_non_convergence():
    """Matching pennies has no pure equilibrium: IBR cycles."""
    pennies = np.array([[[1.0], [-1.0]], [[-1.0], [1.0]]])
    g = PosetalGame.from_tensors([pennies, -pennies], Poset(["u"]), action_sets=[["H", "T"], ["H", "T"]])
    assert g.pure_nash_equilibria() == []
    r = g.iterated_best_response(max_rounds=20)
    assert not r.converged and r.rounds == 20 and len(r.history) == 21


# ---------------------------------------------------------------------------------------
# Random games against brute force
# ---------------------------------------------------------------------------------------
def _random_game(rng, n_players, quant=3, minimize=False):
    ids = [f"P{i}" for i in range(n_players)]
    sizes = [4 + i for i in range(n_players)]
    tensors, posets = {}, {}
    for pi, pid in enumerate(ids):
        names, edges = [safety_rules(2, 1), diamond(), random_dag(4, 0.5, rng, "q")][pi % 3]
        tensors[pid] = rng.integers(0, quant, size=(*sizes, len(names))).astype(float)
        posets[pid] = Poset(names, edges)
    return ids, sizes, tensors, posets


def _ref_nash(ids, sizes, tensors, posets):
    out = []
    for joint in itertools.product(*[range(s) for s in sizes]):
        ok = True
        for ax, pid in enumerate(ids):
            idx = list(joint)
            idx[ax] = slice(None)
            if joint[ax] not in ref_front_pairwise(tensors[pid][tuple(idx)], posets[pid].above):
                ok = False
                break
        if ok:
            out.append(joint)
    return out


@pytest.mark.parametrize("n_players", [1, 2, 3])
def test_random_games_vs_bruteforce(n_players):
    rng = np.random.default_rng(20 + n_players)
    for _ in range(3):
        ids, sizes, tensors, posets = _random_game(rng, n_players)
        ref = _ref_nash(ids, sizes, tensors, posets)
        actions = [[f"{pid}:{a}" for a in range(s)] for pid, s in zip(ids, sizes)]
        g1 = PosetalGame.from_tensors(tensors, posets, action_sets=actions)
        # the same game from callables (per-player metrics, profile dict -> value)
        metrics = {
            pid: [
                Metric(
                    n,
                    lambda prof, T=tensors[pid], j=j, ids=ids: T[tuple(int(prof[q].split(":")[1]) for q in ids) + (j,)],
                )
                for j, n in enumerate(posets[pid].names)
            ]
            for pid in ids
        }
        g2 = PosetalGame(ids, actions, metrics, posets)
        for g in (g1, g2):
            assert g.pure_nash_equilibria_indices() == ref
            assert g.pure_nash_equilibria() == [g.profile_actions(j) for j in ref]
            for joint in itertools.product(*[range(s) for s in sizes]):
                prof = g.profile_actions(joint)
                assert g.is_nash(prof) == (joint in ref)
                for ax, pid in enumerate(ids):
                    idx = list(joint)
                    idx[ax] = slice(None)
                    expect = ref_front_pairwise(tensors[pid][tuple(idx)], posets[pid].above)
                    br = g.best_response(pid, prof)
                    assert br.indices.tolist() == expect
                    assert g.best_response(pid, prof, mode="one").indices[0] in expect
            r = g.iterated_best_response(tie_break="random", seed=0)
            assert not r.converged or r.indices in ref
        np.testing.assert_array_equal(g1.payoffs(ids[0]), g2.payoffs(ids[0]))


def test_lex_mode_vs_enumeration():
    rng = np.random.default_rng(30)
    ids, sizes, tensors, posets = _random_game(rng, 2, quant=4)
    g = PosetalGame.from_tensors(tensors, posets)
    exts = {pid: all_extensions(posets[pid].above) for pid in ids}
    masks = {pid: np.zeros(sizes, dtype=bool) for pid in ids}
    for joint in itertools.product(*[range(s) for s in sizes]):
        for ax, pid in enumerate(ids):
            idx = list(joint)
            idx[ax] = slice(None)
            lex = ref_lex_max(tensors[pid][tuple(idx)], exts[pid])
            masks[pid][joint] = joint[ax] in lex
            br = g.best_response(pid, joint, mode="lex")
            assert isinstance(br, LexSelection) and br.indices.tolist() == lex
    for pid in ids:
        np.testing.assert_array_equal(g.best_response_mask(pid, mode="lex"), masks[pid])
        assert (g.best_response_mask(pid, mode="lex") <= g.best_response_mask(pid)).all()
    ref = [tuple(int(a) for a in j) for j in zip(*np.nonzero(masks[ids[0]] & masks[ids[1]]))]
    assert g.pure_nash_equilibria_indices(mode="lex") == ref


def test_minimize_and_atol_in_games():
    rng = np.random.default_rng(31)
    ids, sizes, tensors, posets = _random_game(rng, 2, quant=5)
    costs = {pid: [posets[pid].names[0]] for pid in ids}
    flipped = {}
    for pid in ids:
        t = tensors[pid].copy()
        t[..., 0] *= -1
        flipped[pid] = t
    a = PosetalGame.from_tensors(tensors, posets)
    b = PosetalGame.from_tensors(flipped, posets, minimize=costs)
    assert a.pure_nash_equilibria() == b.pure_nash_equilibria()
    noisy = {pid: t + rng.uniform(-0.1, 0.1, size=t.shape) for pid, t in tensors.items()}
    c = PosetalGame.from_tensors(noisy, posets, atol=1.0)
    assert c.pure_nash_equilibria() == a.pure_nash_equilibria()  # the noise stays in its grid cell
    prof = (1, 2)
    for pid in ids:
        assert c.best_response(pid, prof).indices.tolist() == a.best_response(pid, prof).indices.tolist()


def test_game_validation():
    po = Poset(["u"])
    with pytest.raises(ValueError, match="NaN"):
        PosetalGame.from_tensors([np.array([[np.nan], [0.0]])], po)
    with pytest.raises(ValueError, match="NaN"):
        g = PosetalGame(["a"], [[0, 1]], {"a": {"u": lambda prof: float("nan")}}, po)
        g.payoffs("a")
    with pytest.raises(ValueError):
        PosetalGame(["a", "a"], [[0], [0]], {"u": lambda prof, p: 0.0}, po)
    with pytest.raises(ValueError):
        PosetalGame(["a"], [[]], {"u": lambda prof, p: 0.0}, po)
    with pytest.raises(ValueError):
        PosetalGame(["a"], [[0]], {"v": lambda prof, p: 0.0}, po)  # metric/poset mismatch
    with pytest.raises(ValueError):
        PosetalGame.from_tensors([np.zeros((2, 3, 1)), np.zeros((2, 2, 1))], po)
    with pytest.raises(ValueError):
        PosetalGame.from_tensors([np.zeros((2, 2))], po, minimize={"zzz": ["u"]})
    g = PosetalGame.from_tensors([np.zeros((2, 3, 1)), np.zeros((2, 3, 1))], po, players=["x", "y"])
    assert g.shape == (2, 3) and g.players == ("x", "y") and g.actions("y") == [0, 1, 2]
    with pytest.raises(KeyError):
        g.best_response("z", (0, 0))
    with pytest.raises(KeyError):
        g.is_nash({"x": 0})
    with pytest.raises(ValueError):
        g.best_response("x", (0, 0), mode="best")  # type: ignore[arg-type]
    assert g.pure_nash_equilibria_indices() == [(a, b) for a in range(2) for b in range(3)]  # all ties


def test_shared_metrics_receive_player_and_lazy_build():
    calls = []

    def dist(prof, player):
        calls.append(player)
        return -abs(prof["x"] - prof["y"]) if player == "x" else float(prof["y"])

    g = PosetalGame(["x", "y"], [[0, 1, 2], [0, 1, 2]], [Metric("m", dist)], Poset(["m"]))
    assert calls == []  # nothing evaluated until needed
    assert g.best_response("x", {"y": 2}).actions == [2]
    assert set(calls) == {"x"} and len(calls) == 9
    assert g.pure_nash_equilibria() == [(2, 2)]
