# sokm-kernel

[![Crates.io](https://img.shields.io/crates/v/sokm-kernel.svg)](https://crates.io/crates/sokm-kernel)
[![Docs.rs](https://docs.rs/sokm-kernel/badge.svg)](https://docs.rs/sokm-kernel)
[![License](https://img.shields.io/crates/l/sokm-kernel.svg)](LICENSE-MIT)

Kernel unit layer for SOKM — activation scoring, one-pass growth, short-term memory, and class inheritance.

Implements kernel units, activation functions, one-pass growth, STM, and class
inheritance from Tetsuya Hoya (2005), *Artificial Mind System: Kernel Memory Approach*.

Builds on [`sokm`](https://github.com/geronimo-iia/sokm-core/tree/main/crates/sokm) (link layer).

## Background

Each input vector is scored against every live kernel using a Gaussian (or compact) radial basis function — selected via `KernelConfig::activation_fn`. If no kernel exceeds the excitation threshold `θ_k`, a new kernel is grown at the input location. Co-activated same-class kernels strengthen their Hebbian links via `sokm`; the graph evolves tick by tick without batch training.

`KernelGraph` combines kernel storage, activation, growth, STM, and propagation into one `tick()` call — the correct Hoya check including both direct and propagated activation.

## What it does

- **Kernel units** — centroid `c`, bandwidth `σ`, class label `η`, excitation counter
- **Gaussian / compact activation** — radial basis scoring, result ∈ (0,1] [Hoya Eqs. 3.8, 3.10]; select via `KernelConfig::activation_fn: ActivationFn`
- **One-pass growth** — new kernel grown only when no existing kernel is excited [Hoya §3.4]
- **Early-exit growth check** — O(1) on familiar input, O(N·D) worst case
- **STM** — short-term memory with min-ε eviction [Hoya p. 164, Eq. 10.5]
- **Class inheritance** — unlabelled kernels inherit class from co-activated labelled neighbours [Hoya §4.3]; newly labelled `(kernel_idx, class)` pairs reported in `KernelTickReport::newly_labelled`
- **`KernelGraph::merge_similar(threshold, w_max)`** — greedy O(n²) kernel consolidation; merges near-duplicate kernels using centroid-weighted average
- **`KernelGraph::maintain(cfg)` / `maintain_with_map(cfg)`** — maintenance pass: compact → merge_similar → compact; caller-driven, not in tick()
- **`KernelStore` setters** — `set_centroid`, `set_sigma`, `set_excitation`, `set_last_activated` for merge/restore
- **`KernelGraph::compute_scores_into(store, x, cfg, out)`** — no-alloc scoring into a caller-provided scratch buffer
- **`KernelGraph`** — convenience wrapper combining all of the above into a single `tick()` call
- **`ConfiguredModality`** — adapter implementing `sokm::Modality` for `KernelGraph` with stored `SokmConfig` + `KernelConfig`; `maintain()` delegates to `KernelGraph::maintain_with_map`

Optional SIMD path via `simd` feature (`wide` crate, `f64x4`) for `compute_scores`
in `tick` — ~2.35× at 358d/10k kernels.

## Usage

```toml
[dependencies]
sokm-kernel = "0.1"

# Optional: SIMD batch scoring
sokm-kernel = { version = "0.1", features = ["simd"] }
```

```rust
use sokm::{DecayMode, SokmConfig};
use sokm::HashEdgeStore;
use sokm_kernel::{DefaultKernelGraph, KernelConfig, KernelGraph, KernelTickParams};

let mut graph: DefaultKernelGraph = KernelGraph::new(
    HashEdgeStore::default(),
    &KernelConfig::default(),
);

let params = KernelTickParams {
    current_tick: 0,
    sokm_cfg: &SokmConfig::default(),
    kernel_cfg: &KernelConfig::default(),
    decay: DecayMode::Apply,
};

// First tick: novel input → kernel grown
let report = graph.tick(&[1.0, 0.0, 0.5], Some(1), &params);
assert!(report.grew);
assert_eq!(graph.kernel_count(), 1);

// Second tick: familiar input → no growth
let params = KernelTickParams { current_tick: 1, ..params };
let report = graph.tick(&[1.0, 0.0, 0.5], Some(1), &params);
assert!(!report.grew);
assert_eq!(graph.kernel_count(), 1);
```

## Features

| Feature | Default | Description |
|---------|---------|-------------|
| `simd`  | off | SIMD batch gaussian scoring via `wide::f64x4` (~2.35× at 358d) |

## Benchmarks

```bash
cargo bench -p sokm-kernel
# With SIMD path:
cargo bench -p sokm-kernel --features simd
```

Covers `gaussian`, `compact`, `should_grow_direct`, and `kernel_graph_tick`
at 16d and 358d across 1k–10k kernels. SIMD bench adds scalar vs `f64x4`
comparison for `compute_scores`.

## Examples

```bash
cargo run -p sokm-kernel --example category_formation
```

Demonstrates autonomous category formation using `SparseEdgeStore`: trains a graph on two labelled
clusters, then classifies novel inputs by nearest kernel.

```text
tick  0: new kernel grown, total = 1  ← novel input: no kernel excited, grow
tick  3: new kernel grown, total = 2  ← second cluster detected, grow again
                                        no further growth: all inputs recognised

Kernels after training: 2             ← exactly 2 kernels for 2 clusters

Classification:
  x=[0.15, 0.25] → predicted=Some(0) (expected 0) ✓
  x=[4.9, 5.1] → predicted=Some(1) (expected 1) ✓
  x=[0.05, 0.05] → predicted=Some(0) (expected 0) ✓
  x=[5.2, 5.3] → predicted=Some(1) (expected 1) ✓

4/4 correct                           ← generalises to unseen inputs
```

```bash
cargo run -p sokm-kernel --example taxonomy
```

Demonstrates `ClassRegistry`, `NetworkOntology`, and the `newly_labelled` event surface.
Grows two kernels (one unlabelled, one labelled `bark`), co-activates them until the
inheritance threshold is reached, then reports the human-readable label transition.

```text
=== Class taxonomy ===
  1 → bark
  2 → engine

Reverse lookup 'bark'    → Some(1)
Next available id          → 3

=== newly_labelled events (inherit_threshold=3) ===
tick 0: grew=true unlabelled kernel seeded at [0,0]
tick 1: grew=true labelled kernel (class=bark) seeded at [2,0]
tick 4: kernel 0 inherited → audio/bark

After 11 ticks: 2 kernel(s)
  kernel 0 → bark
  kernel 1 → bark
```

```bash
cargo build --release -p sokm-kernel --example profile_gaussian
./target/release/examples/profile_gaussian
```

Profiling harness for `should_grow_direct` — 10k kernels × 358d, 500 iterations.
Intended for use with Instruments CPU Profiler or `perf`.

## Crate map

```
sokm              ← link layer + Modality trait                [sokm-core]
sokm-kernel       ← kernel units, growth, STM, ConfiguredModality (this crate) [sokm-core]
sokm-emotion      ← per-kernel emotion variables, global state [sokm-core]
sokm-multimodal   ← cross-modal memory: GestaltKernelGraph (2-modality)
                    + ModalNetwork (N-modality)                 [sokm-core]
```

## Design notes

**Goal:** kernel lifecycle — growth, activation scoring, STM, class inheritance — decoupled from edge mechanics and from upper layers (emotion, memory).

**Why separate from `sokm`:** testable in isolation; `sokm-multimodal` owns two `KernelGraph` instances and one cross-modal edge store independently; merging would force emotion and memory to depend on link mechanics they don't need directly.

**`DefaultKernelStore` only:** Array-of-Structs is the sole provided kernel storage. Struct-of-Arrays was considered for SIMD over all centroids simultaneously but rejected: at typical kernel counts (< 50k) AoS wins on branch predictability and simpler grow/compact code. SIMD is applied per-activation via the `simd` feature, not across the whole store.

**`KernelGraph` takes the edge store by move:** callers choose `HashEdgeStore` for tests or `SparseEdgeStore` for production without changing `KernelGraph` code. The graph owns the store — no shared references across tick boundaries.

**Early-exit growth check:** `should_grow` short-circuits on the first excited kernel — O(1) on familiar inputs, O(N·D) worst case. This is the hottest path in production; profile before changing the exit condition.

## API

| Symbol | Description |
|--------|-------------|
| `KernelGraph::new(edges, cfg)` | Create graph; takes edge store by move |
| `KernelGraph::with_store(edges, kernels, cfg)` | Create with pre-populated kernel store (e.g. after deserialisation) |
| `KernelTickParams { current_tick, sokm_cfg, kernel_cfg, decay }` | Groups the per-loop config params for `tick`; construct once, pass by reference |
| `KernelGraph::tick(x, class, &params)` | One learning step: activate → grow → strengthen → decay → prune → propagate. Returns `KernelTickReport` |
| `KernelTickReport` | `grew: bool`, `activated_kernel: usize`, `activated: Vec<(usize, f64)>`, `scores: Vec<f64>`, `newly_labelled: Vec<(usize, u32)>`, `sokm: SokmReport` |
| `KernelGraph::propagate(x, kernel_cfg, sokm_cfg)` | Binary-gate propagation [Hoya Eq. 4.4] — fired kernels only |
| `KernelGraph::propagate_soft(x, kernel_cfg, sokm_cfg)` | Graded propagation — all kernels with score > 0 |
| `best_match(store, edges, x, sokm_cfg, kernel_cfg)` | Free fn in `query` — kernel index with highest propagated score; `Option<(usize, f64)>` |
| `KernelGraph::compact()` | Prune extinct kernels; returns removed count |
| `KernelGraph::compact_with_map()` | Prune extinct kernels; returns index remapping `Vec<Option<usize>>` |
| `KernelGraph::compact_with_importance(hints, current_tick, importance_threshold)` | Importance-weighted extinction: kernels below `hint[i] / age(i)` threshold are extincted before compaction |
| `KernelGraph::merge_similar(threshold, w_max)` | Greedy O(n²) consolidation; returns merge count |
| `KernelGraph::merge_similar_with_map(threshold, w_max)` | Like above; also returns compaction map |
| `KernelGraph::maintain(cfg)` | compact → merge_similar → compact; caller-driven |
| `KernelGraph::maintain_with_map(cfg)` | Like above; returns composed M1∘M2 index map |
| `KernelConfig::importance_threshold` | `Option<f64>` — used by `compact_with_importance`; `None` disables importance-weighted extinction (backward-compatible default) |
| `KernelConfig::sigma_lr` | `Option<f64>` — adaptive σ learning rate [Hoya §3.4]; `None` disables (default); `Some(α ∈ (0,1))` enables EMA: `σ ← σ + α·(‖x−c‖ − σ)` on each best-match activation |
| `KernelConfig::sigma_min` | `f64` — floor for σ after adaptive update; `0.0` = no floor (default); set to `sigma_0 * 0.1` to prevent near-zero σ in dense clusters |
| `DefaultKernelStore::push(centroid, sigma, label)` | Add kernel manually (bypasses growth rule) |
| `KernelStore::set_centroid(i, c)` | Direct-assignment setter for merge/restore |
| `KernelStore::set_sigma(i, σ)` | Direct-assignment setter for merge/restore |
| `KernelStore::set_excitation(i, ε)` | Direct-assignment setter for merge/restore |
| `KernelStore::set_last_activated(i, t)` | Direct-assignment setter for merge/restore |
| `should_grow_direct(store, x, cfg)` | Growth check without edge access — usable without a full `KernelGraph` |
| `compute_scores(store, x, cfg)` | Raw activation scores for all live kernels |
| `compute_scores_into(store, x, cfg, out)` | No-alloc variant; writes into caller-provided scratch buffer |
| `MergeSimilarConfig { threshold, w_max }` | Config for merge_similar step; set as `KernelConfig::merge_similar` |
| `ActivationFn::Gaussian` / `ActivationFn::Compact` | Activation function selector in `KernelConfig::activation_fn` |
| `Stm::update(idx, store)` / `Stm::blend_output(x, store, alpha)` | STM: record recent activations; blend centroid mean into output |
| `ConfiguredModality::new(edges, sokm_cfg, kernel_cfg)` | Wrap a `KernelGraph` as a `sokm::Modality`; `tick` delegates to `KernelGraph::tick`, `compact` reindexes edges, `maintain` runs full maintenance pass |

## MSRV

Rust 1.95 (stable). No nightly required.

## Reference

Tetsuya Hoya (2005), *Artificial Mind System: Kernel Memory Approach*, Springer.
Equations 3.8, 3.10, 4.1, 4.3–4.7; pp. 40–99, 164.

## License

MIT OR Apache-2.0
