# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-04

### Added
- `Poset`: priority posets over metric names with relations `(lower, higher)`;
  `chain`, `antichain`, `from_levels`, `from_graph`; cycle detection, transitive closure,
  Hasse edges, canonical linear extension, enumeration and counting of linear extensions.
- `pogo.core`: exact vectorised solvers `induced_leq`, `one_maximal`, `lex_argmax`,
  `all_maximal` (sort-filter-skyline), `all_lex_maximal` (LexMax with witness extensions),
  `best_response_tensor`, `best_response_mask`, with proofs in the module docstring.
- `Metric` with per-metric `maximize`, and `PosetalProblem` over arbitrary Python actions or a
  precomputed matrix (`from_matrix`): `one_maximal`, `lex_maximal`, `all_maximal`,
  `all_lex_maximal`, `compare`/`dominates`/`leq`/`is_maximal`.
- `PosetalGame` for finite N-player games with per-player posets and metrics (callables or
  payoff tensors): best responses (`all`/`one`/`lex`), best-response masks, pure Nash
  equilibria (maximal or LexMax), and deterministic iterated best response.
- NaN raises; `atol` is grid rounding (transitive), not a pairwise tolerance.
- Examples (optimisation, games, benchmark) and a test suite with brute-force oracles.
