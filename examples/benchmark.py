"""Benchmark: one_maximal / all_maximal / all_lex_maximal vs naive baselines.

Baselines (exact, but without the structure the fast solvers exploit):

* ``naive`` front: every pair of rows compared with the definition of the induced preorder
  (vectorised over pairs, O(n^2 k^2)); a row is maximal iff nothing is strictly better.
* ``enum`` LexMax: enumerate every linear extension of the poset (``Poset.linear_extension_indices``)
  and take the lexicographic argmax under each (successive filtering), then the union.

Each baseline is run at increasing n per configuration and stopped once the next size is
predicted (from the observed growth exponent) to exceed its time cap. Where a baseline
ran, its result is compared with the fast solver (``agree`` columns).

Grid: poset family x k x data kind x n. Writes ``results.csv``, ``enum_scaling.csv`` and
``README.md`` to ``bench_output/<YYYY-MM-DD_HH-MM-SS>/`` (or ``--out DIR``).

Usage::

    python examples/benchmark.py            # full grid (minutes)
    python examples/benchmark.py --quick    # tiny grid, smoke test
"""

from __future__ import annotations

import argparse
import csv
import itertools
import platform
import sys
import time
from pathlib import Path

import numpy as np

import pogo
from pogo import Poset, all_lex_maximal, all_maximal, one_maximal

NAIVE_CAP_S = 10.0  # never start a naive run predicted to exceed this
ALL_CAP_S = 8.0
LEX_CAP_S = 8.0
ENUM_CAP_S = 8.0
FAST_CAP_S = 20.0
ENUM_MAX_K = 8
MAX_EXT = 400_000


# ---------------------------------------------------------------------------------------
# Posets and data
# ---------------------------------------------------------------------------------------
def fam_chain(k, rng):
    return Poset.chain([f"m{i}" for i in range(k)])


def fam_antichain(k, rng):
    return Poset.antichain([f"m{i}" for i in range(k)])


def fam_dag(k, rng, p=0.15):
    names = [f"m{i}" for i in range(k)]
    perm = rng.permutation(k)
    rel = [(names[perm[a]], names[perm[b]]) for a, b in itertools.combinations(range(k), 2) if rng.random() < p]
    return Poset(names, rel)


def fam_safety_rules_performance(k, rng):
    """safety > (k-1)*2/3 incomparable rules > the rest (performance)."""
    n_rules = max(1, round((k - 1) * 2 / 3))
    return Poset.from_levels(
        [["safety"], [f"rule{i}" for i in range(n_rules)], [f"perf{i}" for i in range(k - 1 - n_rules)]]
    )


def fam_levels(k, rng):
    sizes = [k // 3, k // 3, k - 2 * (k // 3)]
    lv, start = [], 0
    for i, s in enumerate(sizes):
        lv.append([f"L{i}_{j}" for j in range(s)])
        start += s
    return Poset.from_levels([level for level in lv if level])


FAMILIES = {
    "chain": fam_chain,
    "antichain": fam_antichain,
    "dag_p0.15": fam_dag,
    "safety_rules": fam_safety_rules_performance,
    "levels": fam_levels,
}


def gen(kind, n, k, rng, family):
    if kind == "quantized":  # heavy ties, like rounded rule robustness / binary flags
        v = rng.integers(0, 4, size=(n, k)).astype(float)
    elif kind == "anticorrelated":  # simplex points: large fronts
        v = rng.dirichlet(np.ones(k), size=n)
    elif kind == "continuous":
        v = rng.normal(size=(n, k))
    else:
        raise ValueError(kind)
    if family == "safety_rules":
        v[:, 0] = np.where(rng.random(n) < 0.9, 0.0, -1.0)  # 90 % of the alternatives are safe
    return v


# ---------------------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------------------
def naive_front(V: np.ndarray, above: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Rows not strictly dominated by any row, comparing all pairs by the definition."""

    def leq(X, Y):  # X[i] <= Y[j]
        out = np.ones((len(X), len(Y)), dtype=bool)
        win = X[:, None, :] < Y[None, :, :]
        for m in range(X.shape[1]):
            lose = X[:, None, m] > Y[None, :, m]
            out &= ~(lose & ~(win & above[:, m]).any(axis=-1))
        return out

    keep = np.zeros(len(V), dtype=bool)
    for s in range(0, len(V), chunk):
        X = V[s : s + chunk]
        strictly_worse = leq(X, V) & ~leq(V, X).T
        keep[s : s + chunk] = ~strictly_worse.any(axis=1)
    return np.flatnonzero(keep)


def enum_lex_max(V: np.ndarray, exts) -> np.ndarray:
    """LexMax by brute force: lex argmax under every extension, all copies."""
    win = {}
    for e in exts:
        rows = np.arange(len(V))
        for c in e:
            col = V[rows, c]
            rows = rows[col == col.max()]
            if rows.size == 1:
                break
        win.setdefault(V[rows[0]].tobytes(), rows[0])
    hit = np.zeros(len(V), dtype=bool)
    for w in V[list(win.values())]:
        hit |= (V == w).all(axis=1)
    return np.flatnonzero(hit)


def extensions(poset: Poset, limit: int = MAX_EXT):
    return list(itertools.islice(poset.linear_extension_indices(), limit + 1))


# ---------------------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------------------
def predict(hist, n):
    """Predicted time at n from the last two (n, t) points (growth exponent clipped to [1.2, 2.2])."""
    if not hist:
        return 0.0
    n0, t0 = hist[-1]
    expo = 2.0
    if len(hist) >= 2:
        (na, ta), (nb, tb) = hist[-2], hist[-1]
        expo = float(np.clip(np.log(max(tb, 1e-4) / max(ta, 1e-4)) / np.log(nb / na), 1.2, 2.2))
    return t0 * (n / n0) ** expo


def timed(fn, *args, repeat=1):
    """Best-of-``repeat`` wall time of ``fn(*args)`` and its result."""
    best, out = np.inf, None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args)
        best = min(best, time.perf_counter() - t0)
        if best > 1.0:
            break
    return best, out


def fmt(t):
    return "-" if t is None else (f"{t * 1e3:.2f}ms" if t < 1 else f"{t:.2f}s")


# ---------------------------------------------------------------------------------------
# Main grid
# ---------------------------------------------------------------------------------------
def run_grid(quick: bool, log) -> list[dict]:
    n_grid = [100, 300, 1000] if quick else [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 1_000_000]
    ks = [6] if quick else [6, 30]
    configs = [(f, k, kind) for f in FAMILIES for k in ks for kind in ("quantized", "anticorrelated")]
    if not quick:
        configs.append(("safety_rules", 12, "continuous"))
    rows = []
    for ci, (fam, k, kind) in enumerate(configs):
        poset = FAMILIES[fam](k, np.random.default_rng(1000 + ci))
        above = np.asarray(poset.above)
        exts = extensions(poset) if poset.k <= ENUM_MAX_K else None
        hist = {"naive": [], "all": [], "lex": [], "enum": []}
        stop = dict(naive=False, all=False, one=False, lex=False, enum=exts is None)
        for n in n_grid:
            V = gen(kind, n, poset.k, np.random.default_rng(n + 7 * ci), fam)
            row = dict(family=fam, k=poset.k, kind=kind, n=n, n_hasse_edges=len(poset.hasse_edges))
            if not stop["one"]:
                t, idx = timed(one_maximal, V, poset, repeat=3)
                row["t_one"] = t
                stop["one"] = t > FAST_CAP_S
            front = None
            if not stop["all"] and predict(hist["all"], n) > ALL_CAP_S:
                stop["all"] = True
            if not stop["all"]:
                t, front = timed(all_maximal, V, poset, repeat=3 if n <= 100_000 else 1)
                hist["all"].append((n, t))
                row.update(t_all=t, front_size=len(front))
                if "t_one" in row:
                    row["one_in_front"] = bool(np.isin(idx, front))
            if not stop["lex"] and predict(hist["lex"], n) > LEX_CAP_S:
                stop["lex"] = True
            if not stop["lex"]:
                t, lex = timed(all_lex_maximal, V, poset, repeat=3 if n <= 100_000 else 1)
                hist["lex"].append((n, t))
                row.update(t_lex=t, lex_size=len(lex.indices))
                if "t_one" in row:
                    row["one_class"] = int((V == V[idx]).all(axis=1).sum())
                if front is not None:
                    row["lex_in_front"] = bool(np.isin(lex.indices, front).all())
                if not stop["enum"] and predict(hist["enum"], n) > ENUM_CAP_S:
                    stop["enum"] = True
                if not stop["enum"] and len(exts) <= MAX_EXT:
                    t_e, en = timed(enum_lex_max, V, exts, repeat=1)
                    hist["enum"].append((n, t_e))
                    row.update(n_ext=len(exts), t_enum=t_e, enum_agree=bool(np.array_equal(en, lex.indices)))
            if front is not None and not stop["naive"]:
                if predict(hist["naive"], n) > NAIVE_CAP_S:
                    stop["naive"] = True
                else:
                    t, ref = timed(naive_front, V, above, repeat=1)
                    hist["naive"].append((n, t))
                    row.update(t_naive=t, naive_agree=bool(np.array_equal(ref, front)), speedup_all=t / row["t_all"])
            rows.append(row)
            log(
                f"  {fam:<12} k={poset.k:2d} {kind:<14} n={n:8d}  one={fmt(row.get('t_one'))} "
                f"all={fmt(row.get('t_all'))} lex={fmt(row.get('t_lex'))} naive={fmt(row.get('t_naive'))} "
                f"enum={fmt(row.get('t_enum'))} |lex|={row.get('lex_size', '-')} |all|={row.get('front_size', '-')}"
            )
            if stop["one"] and stop["all"] and stop["lex"]:
                break
    return rows


def enum_scaling(quick: bool, log) -> list[dict]:
    """LexMax vs enumerating every linear extension, growing k at fixed n."""
    ks = [4, 6] if quick else [4, 5, 6, 7, 8, 9, 10]
    n = 1_000 if quick else 10_000
    rows = []
    for fam in ("antichain", "dag_p0.15", "safety_rules", "levels"):
        for kind in ("quantized", "anticorrelated"):
            per_ext = None
            for k in ks:
                poset = FAMILIES[fam](k, np.random.default_rng(5000 + k))
                V = gen(kind, n, poset.k, np.random.default_rng(6000 + k), fam)
                t_lex, lex = timed(all_lex_maximal, V, poset, repeat=3)
                t_all, front = timed(all_maximal, V, poset, repeat=3)
                row = dict(family=fam, k=poset.k, kind=kind, n=n, t_lex=t_lex, t_all=t_all)
                row.update(lex_size=len(lex.indices), front_size=len(front))
                e_p = poset.count_linear_extensions()
                row["n_ext"] = e_p
                pred = None if per_ext is None else per_ext * e_p
                if e_p > MAX_EXT or (pred is not None and pred > ENUM_CAP_S):
                    row["t_enum_predicted"] = pred
                else:
                    exts = extensions(poset)
                    t_e, en = timed(enum_lex_max, V, exts, repeat=1)
                    per_ext = t_e / len(exts)
                    row.update(t_enum=t_e, speedup_enum=t_e / t_lex, enum_agree=bool(np.array_equal(en, lex.indices)))
                rows.append(row)
                log(
                    f"  enum {fam:<12} k={poset.k:2d} {kind:<14} e(P)={e_p} lex={fmt(t_lex)} all={fmt(t_all)} "
                    f"enum={fmt(row.get('t_enum'))} agree={row.get('enum_agree', '-')}"
                )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def readme(rows, erows, meta) -> str:
    bad = meta["disagreements"]
    lines = [
        "# PoGO benchmark",
        "",
        f"pogo {meta['pogo']}, numpy {meta['numpy']}, python {meta['python']}, {meta['platform']}. "
        f"Total {meta['total_s']:.0f} s. Disagreements with the baselines: {bad}.",
        "",
        "Times are best-of-3 wall clock (indicative only). `one` = `one_maximal`, `all` = `all_maximal`, "
        "`lex` = `all_lex_maximal`, `naive` = all-pairs front from the definition, `enum` = LexMax by "
        "enumerating every linear extension.",
        "",
        "| family | k | kind | n | \\|lex\\| | \\|all\\| | one | all | lex | naive | enum |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['family']} | {r['k']} | {r['kind']} | {r['n']:,} | {r.get('lex_size', '-')} | "
            f"{r.get('front_size', '-')} | {fmt(r.get('t_one'))} | {fmt(r.get('t_all'))} | {fmt(r.get('t_lex'))} | "
            f"{fmt(r.get('t_naive'))} | {fmt(r.get('t_enum'))} |"
        )
    lines += [
        "",
        "## LexMax vs extension enumeration, growing k",
        "",
        "| family | k | kind | e(P) | \\|lex\\| | \\|all\\| | lex | all | enum |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in erows:
        en = fmt(r.get("t_enum")) if "t_enum" in r else f"pred {fmt(r.get('t_enum_predicted'))}"
        lines.append(
            f"| {r['family']} | {r['k']} | {r['kind']} | {r['n_ext']} | {r['lex_size']} | {r['front_size']} | "
            f"{fmt(r['t_lex'])} | {fmt(r['t_all'])} | {en} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="tiny grid (smoke test)")
    ap.add_argument("--out", type=Path, default=None, help="output directory")
    args = ap.parse_args()
    out = args.out or Path("bench_output") / time.strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=False)
    log_fh = open(out / "benchmark.log", "w")

    def log(msg: str) -> None:
        print(msg)
        log_fh.write(msg + "\n")
        log_fh.flush()

    t0 = time.perf_counter()
    log(f"output {out}")
    rows = run_grid(args.quick, log)
    erows = enum_scaling(args.quick, log)
    bad = sum(
        r.get(key) is False
        for r in rows + erows
        for key in ("naive_agree", "enum_agree", "one_in_front", "lex_in_front")
    )
    meta = dict(
        pogo=pogo.__version__,
        numpy=np.__version__,
        python=sys.version.split()[0],
        platform=platform.platform(),
        total_s=time.perf_counter() - t0,
        disagreements=bad,
    )
    write_csv(out / "results.csv", rows)
    write_csv(out / "enum_scaling.csv", erows)
    (out / "README.md").write_text(readme(rows, erows, meta))
    log(f"total {meta['total_s']:.1f} s; disagreements: {bad}; wrote {out}")
    log_fh.close()
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
