# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] — 2026-08-13

Introduces the **`Modality` trait** and **`ModalNetwork`** — a unified N-modality topology with two-phase tick, cross-edge propagation, and `recall`/`recall_path`. Adds **kernel lifecycle management** (`maintain`: compact + greedy merge-similar) and **class alignment** for cross-modal equivalence constraints. Performance: no-alloc scoring via `scores_scratch`, zero-alloc `CrossEdgeStore` iterators.

### Added
- `ActivationFn` enum in `sokm-kernel` — `Gaussian` (default) or `Compact` (Hoya Eq 3.9, no `exp()`); set via `KernelConfig::activation_fn`
- `Modality` trait, `ModalInput`, `ModalityReport` in `sokm`; `Modality: Send + Sync`
- `ConfiguredModality<S,K>`, `EmotionalConfiguredModality<S,K,P>`, `ConfiguredGestaltModality` — `Modality` adapters
- `impl Modality for EmotionalKernelGraph` — uses `emotion.optimal` as `e_target`
- `ModalNetwork` — N-modality directed topology; two-phase tick, `recall`/`recall_path`, `compact`
- `ModalNetworkBuilder` — `build()` → `Result<ModalNetwork, NetworkBuildError>` (`#[must_use]`); `build_with_ontology()` variant
- `NetworkTickReport` — `modalities: Vec<ModalityReport>`, `cross_strengthened`, `cross_pruned`, `newly_labelled`
- `KernelTickParams` — bundles `current_tick`, `sokm_cfg`, `kernel_cfg`, `decay`; `KernelGraph::tick` takes `&KernelTickParams`
- `DecayMode::Freeze` — read-only tick; `strengthened=0`, `pruned=0`, no edge mutations
- `ClassRegistry`, `ModalityDescriptor`, `NetworkOntology` — advisory class-name layer, serialisable independently
- `GestaltKernelGraph::dim1()` / `dim2()`, `compact_with_map()` — accessors and `(map1, map2)` remapping
- `DefaultKernelStore::touch` — high-water mark: `last_activated` only advances forward
- `KernelConfig::validate()` — rejects `p1_kernel: Some(0)` with `InvalidP1Kernel`
- `SparseEdgeStore::compact` — handles `pending_not_empty` path
- Examples: `modal_network.rs`, `taxonomy.rs`, `ontology.rs`, `convergence.rs`, `compact_lifecycle.rs`, `kernel_count.rs`, `memory_footprint.rs`
- `KernelGraph::maintain(cfg)` / `maintain_with_map(cfg)` — compact extinct kernels then greedy-merge similar ones; returns composed M1∘M2 index map
- `Modality::maintain()` + all modality adapter impls and `ModalNetwork::maintain()` — propagates reindex maps through cross edges
- `compute_scores_into(store, x, cfg, out)` — no-alloc variant; writes into `KernelGraph::scores_scratch`
- `ClassAlignment` / `ClassAlignmentKey` — directed cross-modal class equivalence table; `ModalNetwork::alignment` API; consulted by `cross_strengthen_deltas` when `require_class_match=true`
- `NetworkOntology` per-modality: `classes_for(modal_idx)` / `classes_for_mut(modal_idx)` accessors
- `KernelUnit::birth_tick: u64` — tick at which kernel was grown; immutable after creation
- `KernelConfig::importance_threshold: Option<f64>` — when `Some`, disables age-only extinction; use with `compact_with_importance`
- `KernelGraph::compact_with_importance(hints, current_tick, threshold)` — importance-weighted extinction: extinctes kernels where `hints[i] / age_i < threshold` before compacting; available on `KernelGraph`, `Modality` impls, and `ModalNetwork`

### Changed (breaking)
- `compute_scores`, `max_activation`, `KernelGraph::propagate_soft`, `GestaltKernelGraph::score` — all gain `cfg: &KernelConfig` param
- serde unconditional dependency across all crates — drop `features = ["serde"]`; 43 `cfg_attr` guards removed
- `KernelConfig::p1_kernel: u64` → `Option<u64>`; `label_inherit_threshold: u32` → `Option<u32>`; `CrossSokmConfig::p1: u64` → `Option<u64>`
- `GestaltKernelGraph` owns `dim1`/`dim2`; `GestaltConfig` derives `Default`; `tick` takes single `x: &[f64]` split internally
- `recall_from_modal1` / `recall_from_modal2` → unified `recall_from(x, src, cfg)` — `src=0` cues modal1→modal2, `src=1` reverses
- `impl Modality for GestaltKernelGraph` removed — use `ConfiguredGestaltModality`
- `CrossEdgeStore`: `weights` + `ticks` → `edges: HashMap<(usize,usize),(f64,u64)>` — serde incompatible with 0.3.x
- `CrossConfigError::InvalidDim1` / `InvalidDim2` removed
- `ModalInput.tick` → `ModalInput.event_time`; `ModalityReport` gains `event_time: u64`
- `NetworkTickReport` derives `Clone`; `EmotionConfigError` is `#[non_exhaustive]`; `Sokm`/`Kernel` variants added
- `Modality` and `GlobalEmotionPolicy` gain `Send + Sync` supertraits
- `NetworkOntology.classes` public field removed → use `classes_for(modal_idx)`
- `cross_strengthen_deltas(modal1, modal2, cfg)` → 6-arg form adding `src`, `dst`, `alignment`
- All `#[non_exhaustive]` removed from output types (`ModalityReport`, `NetworkTickReport`, `KernelTickReport`, `EmotionalTickReport`, `SokmReport`) — struct-literal construction now allowed; versioning policy at `docs/decisions/0.4.0/versioning-policy.md`
- `ModalNetwork::connect(src, dst)` → `Result<(), NetworkBuildError>` — returns `Err(CrossEdgeAlreadyRegistered)` if connection already exists
- `ClassRegistry::next_available()` → `Option<u32>` — returns `None` when `max_id == u32::MAX` (was: `u32::MAX.wrapping_add(1)` overflow)

### Fixed
- `top_n`, `recall_from`, `recall`, `recall_path`: `partial_cmp` → `f64::total_cmp` — deterministic sort, correct NaN handling
- `EmotionalGraphConfig::validate()` delegates to `SokmConfig::validate()` and `KernelConfig::validate()`
- `KernelGraph::tick`: `activated_kernel` fallback guarded by `debug_assert!`
- `DefaultKernelStore::touch`: backward-time tick no longer decreases `last_activated` — fixes spurious extinction
- `CrossEdgeStore::strengthen` — one-pass override, eliminates redundant HashMap lookup

### Performance
- `CrossEdgeStore::targets()`/`sources()` return `impl Iterator` (zero Vec alloc); 54× speedup on `cross_propagate_soft` at 10k edges
- `compute_scores` per-tick Vec eliminated via `scores_scratch`; 2–4% improvement on bench

### Documentation
- `docs/decisions/0.4.0/`: 14 decision docs (v0.4.0 architectural decisions + Wave 3–4 additions)
- `docs/algorithm.md`: Eq 4.7 intra-modal strengthen marked `[EXTENSION]`; cross-modal asymmetry documented
- `docs/theory.md`: approximation error bound — O(θ_k) error, O(1/θ_k²) kernel support


## [0.3.0] - 2026-07-30

### Added
- `sokm-multimodal` crate: Gestalt K³ cross-modal memory — two modalities coupled via directed bipartite cross-edge store
- `GestaltKernelGraph<S1, S2, K1, K2>`: generic cross-modal graph; `DefaultGestaltGraph` concrete alias
- `GestaltConfig`, `CrossSokmConfig`, `CrossConfigError`: cross-modal configuration and validation
- `CrossStore` trait, `CrossEdgeStore`: HashMap-backed directed bipartite edge store
- `cross_propagate_soft`, `cross_propagate_soft_reverse`, `cross_strengthen_deltas`: free-function primitives
- Cross-modal invariants (#8–#10), equations, and integration decision doc in `docs/`
- Criterion benchmarks: `gestalt_tick_sparse` (SparseEdgeStore), `gestalt_tick_no_class_match`, `compact_reindex` (extinction fraction vs reindex cost), `recall_simd` (simd feature), all parametrized over `(n,d)` pairs including 358d
- `examples/convergence.rs`: 2-class cross-modal convergence validation (500 ticks)
- `examples/compact_lifecycle.rs`: extinct kernel pruning, reindex, and post-compact recall verification
- `examples/memory_footprint.rs`: analytical `CrossEdgeStore` memory estimate at 1k–500k edges
- `docs/decisions/0.3.0/`: four decision docs — sources-reverse-index, simd-not-recommended, compact-call-timing, two-modality-scope

### Changed
- Workspace version bumped to `0.3.0`
- `CrossEdgeStore::sources()` now O(1) via reverse index (was O(E) full scan)

## [0.2.0] - 2026-07-30

### Added
- `sokm-emotion` crate: per-kernel emotion variables, 2D global state `(E₁, E₂)`, attentive condition [Hoya Eqs. 10.6–10.8]
- `GlobalEmotionPolicy` trait: `IdentityPolicy` (exact Hoya), `ClampPolicy`, `DecayPolicy`
- `salience()` for emotion-weighted recall scoring
- Two examples: `emotional_learning`, `policy_comparison`
- Emotion invariants, equations, and decision doc in `docs/`
- `examples compile` step in pre-release checklist

### Changed
- Workspace version bumped to `0.2.0`

## [0.1.1] - 2026-07-30

### Changed
- Reordered declarations in `sokm-kernel/src/config.rs`, `sokm/src/config.rs`, and `sokm/src/ops.rs` to follow conventional Rust order: types before impls, enums before `impl Default`, private helper fns after impls

## [0.1.0] - 2026-07-30

### Added
- Initial release of `sokm` and `sokm-kernel`
