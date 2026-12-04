"""Cross-check PoGO against the solver it was migrated from (``posetal_optimizer.py``).

The original single-file module needs numpy + networkx; it is imported directly from its
file, so nothing else from its project is required. Every result must match **exactly**: indices, LexMax witnesses,
default linear extensions, best-response masks.

Usage::

    python tools/crosscheck_original.py /path/to/posetal_optimizer.py [--quick]

Not part of the installed package.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pogo  # noqa: E402


def load_original(path: Path):
    spec = importlib.util.spec_from_file_location("posetal_optimizer_original", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def random_dag(k, p, rng):
    names = [f"m{i}" for i in range(k)]
    perm = rng.permutation(k)
    edges = [(names[perm[a]], names[perm[b]]) for a, b in itertools.combinations(range(k), 2) if rng.random() < p]
    return names, edges


def safety_rules(k):
    n_rules = max(1, round((k - 1) * 2 / 3))
    rules = [f"rule{i}" for i in range(n_rules)]
    perf = [f"perf{i}" for i in range(k - 1 - n_rules)]
    return ["collision"] + rules + perf, [(r, "collision") for r in rules] + [(p, r) for r in rules for p in perf]


def levels(k):
    sizes = [max(1, k // 3), max(1, k // 3), max(1, k - 2 * max(1, k // 3))]
    lv, names = [], []
    for i, s in enumerate(sizes):
        lv.append([f"L{i}_{j}" for j in range(s)])
        names += lv[-1]
    return names, [(lo, hi) for i in range(len(lv) - 1) for hi in lv[i] for lo in lv[i + 1]]


def poset_family(name, k, rng):
    names = [f"m{i}" for i in range(k)]
    if name == "chain":
        return names, [(names[i], names[i + 1]) for i in range(k - 1)]
    if name == "antichain":
        return names, []
    if name == "safety_rules":
        return safety_rules(k)
    if name == "levels":
        return levels(k)
    return random_dag(k, float(rng.uniform(0.05, 0.7)), rng)


def gen(kind, n, k, rng):
    if kind == "continuous":
        return rng.normal(size=(n, k))
    if kind == "quantized":
        return rng.integers(0, 3, size=(n, k)).astype(float)
    if kind == "binary":
        return rng.integers(0, 2, size=(n, k)).astype(float)
    if kind == "duplicates":
        pool = rng.integers(0, 4, size=(max(2, n // 8), k)).astype(float)
        return pool[rng.integers(0, len(pool), size=n)]
    if kind == "anticorrelated":
        return rng.dirichlet(np.ones(k), size=n)
    raise ValueError(kind)


def random_extension(above, rng):
    k = len(above)
    left, out = set(range(k)), []
    while left:
        avail = sorted(m for m in left if not any(above[h, m] for h in left if h != m))
        pick = avail[int(rng.integers(0, len(avail)))]
        out.append(pick)
        left.remove(pick)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=Path)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    orig = load_original(args.original)
    rng = np.random.default_rng(args.seed)
    counts = dict(instances=0, structure=0, one=0, all=0, lex=0, br_tensor=0, br_mask=0, leq=0)
    t0 = time.perf_counter()
    fams = ["chain", "antichain", "safety_rules", "levels", "dag"]
    kinds = ["continuous", "quantized", "binary", "duplicates", "anticorrelated"]
    ks = [1, 2, 3, 5, 8] if args.quick else [1, 2, 3, 4, 5, 6, 8, 12, 20, 30]
    ns = [1, 2, 10, 200] if args.quick else [1, 2, 3, 10, 50, 200, 2000, 20000]
    reps = 1 if args.quick else 2
    for fam, k, kind, n, _ in itertools.product(fams, ks, kinds, ns, range(reps)):
        if n > 2000 and k > 12 and kind == "anticorrelated":
            continue  # huge fronts: slow in both, adds nothing
        names, edges = poset_family(fam, k, rng)
        k = len(names)
        s_old = orig.poset_structure(names, edges)
        p_new = pogo.Poset(names, edges)
        assert np.array_equal(s_old.above, p_new.above), (fam, k)
        assert tuple(s_old.extension) == p_new.extension_indices, (fam, k)
        assert sorted(s_old.edges) == p_new.hasse_edges, (fam, k)
        counts["structure"] += 1
        V = gen(kind, n, k, rng)
        for atol in (0.0, 0.5) if kind in ("continuous", "anticorrelated") else (0.0,):
            exts = [None] + [random_extension(p_new.above, rng) for _ in range(2)]
            for ext in exts:
                a = orig.one_maximal(V, names, edges, atol=atol, extension=ext)
                b = pogo.one_maximal(V, p_new, atol=atol, extension=ext)
                assert a == b, ("one", fam, k, kind, n, atol, ext)
                counts["one"] += 1
                a = orig.all_maximal(V, names, edges, atol=atol, extension=ext)
                b = pogo.all_maximal(V, p_new, atol=atol, extension=ext)
                assert np.array_equal(a, b), ("all", fam, k, kind, n, atol, ext)
                counts["all"] += 1
                a = orig.all_lex_maximal(V, names, edges, atol=atol, extension=ext)
                b = pogo.all_lex_maximal(V, p_new, atol=atol, extension=ext)
                assert np.array_equal(a.indices, b.indices), ("lex", fam, k, kind, n, atol, ext)
                assert np.array_equal(a.witnesses, b.witnesses), ("lex-witness", fam, k, kind, n, atol, ext)
                counts["lex"] += 1
            if n <= 50:
                X = V[:, None, :]
                Y = V[None, :, :]
                assert np.array_equal(
                    orig.induced_leq(X, Y, names, edges, atol=atol), pogo.induced_leq(X, Y, p_new, atol=atol)
                )
                counts["leq"] += 1
        counts["instances"] += 1
    # payoff tensors (games)
    for t in range(40 if args.quick else 200):
        n_players = int(rng.integers(1, 4))
        sizes = [int(rng.integers(1, 7)) for _ in range(n_players)]
        k = int(rng.integers(1, 7))
        names, edges = poset_family(fams[t % len(fams)], k, rng)
        k = len(names)
        p_new = pogo.Poset(names, edges)
        T = gen(kinds[t % len(kinds)], int(np.prod(sizes)), k, rng).reshape(*sizes, k)
        atol = 0.5 if t % 3 == 0 else 0.0
        for axis in range(n_players):
            assert np.array_equal(
                orig.best_response_mask(T, axis, names, edges, atol=atol),
                pogo.best_response_mask(T, axis, p_new, atol=atol),
            )
            counts["br_mask"] += 1
            for joint in itertools.islice(itertools.product(*[range(s) for s in sizes]), 20):
                assert np.array_equal(
                    orig.best_response_tensor(T, axis, joint, names, edges, atol=atol),
                    pogo.best_response_tensor(T, axis, joint, p_new, atol=atol),
                )
                counts["br_tensor"] += 1
    dt = time.perf_counter() - t0
    print(f"numpy {np.__version__}, python {sys.version.split()[0]}, {dt:.1f} s")
    print("all identical:", ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
