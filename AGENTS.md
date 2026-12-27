# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One person works on this repo, often with
several agent sessions running in parallel on the same machine, so assume
another session may be changing things at the same time.

## What this repo is

A Rust port of [EVoC](https://github.com/TutteInstitute/evoc) (embedding vector
oriented clustering), plus a PyO3 wrapper:

- `src/`: the Rust core, crate `evoc-rs`. kNN via `ann-search-rs`, then the
  fuzzy graph, embedding, MST and persistence clustering. Errors in
  `src/errors.rs`, one enum.
- `python/`: the PyO3 extension (`python/src/`, crate `evoc-rs-py`, module
  `evoc_rs._evoc_rs`) and the thin `evoc_rs` Python package over it
  (`python/evoc_rs/`: `EVoC`, `EVoCGpu`, validation). Its own cargo workspace
  root and its own version and CHANGELOG. Docs site in `python/docs/`
  (Zensical).
- Upstream: `ann-search-rs` owns every kNN backend. Backend bugs get fixed
  there, not patched over here.

## Commands

```bash
# CPU-only build/test (matches CI test-cpu)
cargo test --release --no-default-features

# GPU-enabled build/test (matches CI test-gpu, needs Vulkan/Metal/CUDA)
cargo test --release --all-features -- --no-capture

# Single test
cargo test --release --no-default-features integration_01_mst_two_clusters

# MLX build/test (Apple Silicon, needs `brew install mlx-c`)
cargo test --release --features mlx --test integration_tests_mlx

# Feature-gated code
cargo build --features gpu
cargo doc --no-deps --all-features --open
```

Linux GPU CI installs Vulkan (`libvulkan1`, `mesa-vulkan-drivers`) and sets `WGPU_BACKEND=vulkan`.

Python, from `python/`:

```bash
uv sync                           # environment, dev group included
uv run maturin develop --release  # build the extension into the venv (add --features mlx on a Mac)
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
```

## Architecture

Library crate (`src/lib.rs`) exposing two top-level entry points that share the same 6-stage pipeline:

- `evoc(...)`: CPU pipeline
- `evoc_gpu::<T>(..., device: cubecl::Device, ...)`: GPU kNN, CPU everything else (only under `gpu` feature)

Both take anything implementing `EvocMatrix<T>` (faer, ndarray, or a row-major `(&[T], n, d)` tuple) of shape `(n_points, n_features)` and return `Result<EvocResult<T>, EvocErrors>`. After stage 1 both hand off to the private `evoc_from_knn`, so stages 2 to 6 exist once.

**Pipeline stages** (in order, matched between CPU and GPU paths):

1. kNN graph: `nearest_neighbours::{cpu, gpu}` dispatches to backends in `ann-search-rs` (CPU: `nndescent`, `hnsw`, `annoy`, `ivf`, `kmknn`, `balltree`, `exhaustive`, `pipnn`, plus `exhaustive_mlx`, `ivf_mlx`, `nndescent_mlx`, `pipnn_mlx` when MLX is compiled in; GPU: `exhaustive_gpu`, `ivf_gpu`, `nndescent_gpu`, `pipnn_gpu`). Can be short-circuited with `precomputed_knn`. The IVF-family backends and `kmknn` train their centroids with the k-means named by `k_means` (`"emeans"`, the `ann-search-rs` default since 0.13, or `"lloyd"`), parsed once in `nearest_neighbours::parse_k_means`. NNDescent seeding trees come from `nnd_n_trees` (CPU, MLX) or `n_tree` (GPU); `None` keeps the backend default. PiPNN takes its build from `pipnn: Option<PipnnParams>` on both parameter structs; the CPU beam width is `pipnn_ef_search` (default 64), the wgpu one `beam_width` (MLX runs at the ann-search-rs default). The wgpu and MLX PiPNN variants build on the CPU and only search on the device. Every knob added to `NearestNeighbourParamsEvoc` also goes through `python/src/params.rs` (`NnArgs`), `python/src/evoc.rs` (`run_evoc` signature) and `python/evoc_rs/estimator.py`; GPU knobs likewise through `NnGpuArgs` and `run_evoc_gpu` in `python/src/evoc_gpu.rs`.
2. Fuzzy simplicial set: `graph::fuzzy_graph` smooths kNN into a weighted symmetric graph (COO), then `coo_to_adjacency_list`.
3. Label propagation init: `graph::label_prop::label_propagation_init` gives the embedding a starting layout.
4. Node embedding: `graph::embedding::evoc_embedding` runs the EVoC gradient (modified UMAP repulsion tuned by `noise_level`) with Adam.
5. MST + linkage: `clustering::mst::build_mst` uses mutual reachability distances via `clustering::kd_tree`; `clustering::linkage::mst_to_linkage_tree` produces the hierarchy.
6. Cluster extraction: either `clustering::persistence::build_cluster_layers` (returns multi-layer hierarchy, ranked by persistence) OR `search_for_n_clusters` (binary-searches `min_cluster_size` when `EvocParams::approx_n_clusters` is set).

### Traits and generics

Everything is generic over `T: EvocFloat` (`src/utils/traits.rs`) which composes `Float + FromPrimitive + ToPrimitive + Send + Sync + Sum + Default + SimdDistance + AddAssign + ComplexField + RealField + 'static`. This is a blanket impl, not something to implement manually. It works for `f32` and `f64` on the CPU path. **GPU path is `f32` only** (WGSL has no `f64`, and consumer GPUs cripple `f64` throughput).

### Precision

`T` is not the working precision everywhere. Every kNN backend bar the CPU `exhaustive` searches in `f32` and casts the distances up to `T`, and self is removed by index because narrowing turns distinct points into duplicates. PCA centring and SVD (`pca_init`) and the persistence curve always run in `f64`. Everything else stays in `T`.

Carrying more in `f64` was measured at 20k points and 16 seeds: data coarsening, layout centring, recomputing kNN distances and edge weights gave no measurable improvement in clustering or in `f32`/`f64` agreement, so do not retry them without new evidence. `f32` and `f64` still disagree on near-duplicate cosine data. That predates the `f32` search and is undiagnosed.

### Feature gate

The `gpu` feature turns on `ann-search-rs/gpu` + the `cubecl` dependency. Everything GPU-related is behind `#[cfg(feature = "gpu")]`:

- `src/nearest_neighbours/nearest_neighbour_gpu.rs`
- `evoc_gpu` in `src/lib.rs`
- `NearestNeighbourParamsGpuEvoc` re-export in `src/prelude.rs`
- `tests/integration_tests_gpu.rs` (guarded with `#![cfg(feature = "gpu")]`)

When adding GPU-touching code, mirror this pattern.

The `mlx` feature turns on `ann-search-rs/mlx`, but the gate is `#[cfg(mlx_available)]`, not the feature. ann-search-rs links mlx-c and exports `DEP_MLXC_AVAILABLE=1` only when it found the library; `build.rs` turns that into `cfg(mlx_available)`. Without mlx-c the feature is on but the MLX code is left out, and `MLX_AVAILABLE` reports `false`. The MLX backends are extra `AnnSearch` variants in `nearest_neighbour_cpu.rs`, not a separate entry point. `tests/integration_tests_mlx.rs` is guarded with `#![cfg(mlx_available)]`.

### Prelude

`src/prelude.rs` re-exports the trait `EvocFloat`, `EvocErrors`, `EvocEmbeddingParams`, `NearestNeighbourParamsEvoc`, `CoordinateList`, `PipnnParams` (from ann-search-rs), the `Verbosity` enum + `parse_verbosity_level`, and the type aliases `EvocKnnResults<T>` / `PreComputedKnn<T>`. Consumers use `use evoc_rs::prelude::*;`. Keep new public types in scope by adding them here.

### Verbosity

Numeric API: `0 = Quiet`, `1 = Normal`, `2 = Detailed`. `parse_verbosity_level` maps to the `Verbosity` enum; both `evoc` and `evoc_gpu` accept `usize` for FFI ergonomics.

## Conventions

- Rust 2024 edition, MSRV whatever `dtolnay/rust-toolchain@stable` resolves to in CI.
- `#![warn(missing_docs)]` at the crate root: public items need doc comments.
- `#![allow(clippy::needless_range_loop)]` is applied at both the crate root and in tests: indexed loops are used deliberately for readability in numerical kernels; keep them when hot.
- Errors flow through `EvocErrors` (`thiserror`), which currently just wraps `ann_search_rs::errors::AnnSearchErrors`.
- Version bumps happen in `Cargo.toml`, README install snippets, and `CHANGELOG.md` together. The Python package (`python/`) versions independently, with its own `python/CHANGELOG.md`.

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

Heavy work goes to Rust. Python validates inputs, calls into Rust and hands
back numpy arrays. No numerics in Python.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency (or upstream ann-search-rs) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being
  clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no
  `*Manager`, `*Factory`, `*Service`, no builder for a struct with three
  fields. Plain functions and flat data first; a trait earns its place when
  there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding
  or tests nobody asked for. Doc comments are not optional, see the style guides.
- Validate inputs once, at the boundary. Don't check the same thing in both
  Python and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never
  narrate the code, never leave tombstones for removed code. Delete dead code
  outright.
- If a docstring and the function body disagree, the body wins: fix the
  docstring.
- Don't guess APIs or signatures. Read the source (including the upstream
  crate in `~/.cargo/registry`) or ask. If a file is truncated or the task is
  unclear, ask.
- `pub` Rust items and public Python names may be used by other packages. Ask
  before removing them.
- Don't touch `README.md` or `CHANGELOG.md` unless asked. If a change alters
  behaviour, API or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a
  number or a passing test says so. Don't name a bottleneck before the stages
  are timed. Reference values from the Python evoc or R come from running
  them, never from memory.
- British English everywhere: `normalise`, `behaviour`, `serialise`.
- No emojis. No em dashes as punctuation.

## Working on this repo

- One branch (or worktree) per task. Never push to `main`, never merge, never
  publish or bump versions unless asked. The owner reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no
  body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`.
- Before planning, before each commit and before handing back, check `main`
  for drift (`git log --oneline HEAD..main`) and rebase if it moved. On
  conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the
  other sessions on the machine, run nothing heavy during someone else's run,
  and mark numbers from an overlapping run as suspect.

## Upstream reference

Port of the Python [evoc](https://github.com/TutteInstitute/evoc) by Leland McInnes. When behaviour diverges from the reference, the Python implementation is the source of truth (see the tie-breaking comment in `search_for_n_clusters`: "matches Python").

One deliberate exception, in `graph::fuzzy_graph::symmetrise_graph`. The reference evaluates the t-conorm as the bare `a + b - a*b` (`graph_construction.py:184`), which is not exact at its endpoint; this crate snaps it. Upstream also thresholds label propagation on exactly 1.0 (`label_propagation.py:41`), and roughly 7% of graph edges carry exactly that weight, so the rounding decided whether a node was labelled at all and `f32` and `f64` returned materially different clusterings of the same data. Reproducibility across precisions was judged worth more than bit-parity with the reference, particularly since the GPU path is `f32`-only and would otherwise not be checkable against the CPU one. `integration_12_precisions_agree` guards it. Any further divergence should clear the same bar: a measured correctness property, documented at the site, with a test.
