# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `KernelGraph::maintain(cfg)` / `maintain_with_map(cfg)` — compact extinct kernels then greedy-merge similar ones (`MergeSimilarConfig`); returns composed M1∘M2 index map
- `Modality::maintain()` + impls on all modality adapters and `ModalNetwork` — propagates reindex maps through cross edges
- `compute_scores_into(store, x, cfg, out)` — no-alloc scoring variant; writes into pre-allocated `scores_scratch` on `KernelGraph`
- `ClassAlignment` / `ClassAlignmentKey` — directed cross-modal class equivalence table; `ModalNetwork::alignment` API; consulted by `cross_strengthen_deltas` when `require_class_match=true`
- `NetworkOntology` now per-modality: `Vec<ClassRegistry>` internally; `classes_for(modal_idx)` / `classes_for_mut(modal_idx)` accessors

### Changed (breaking)
- `NetworkOntology.classes` public field removed → use `classes_for(modal_idx)`
- `cross_strengthen_deltas(modal1, modal2, cfg)` → 6-arg form adding `src`, `dst`, `alignment`

### Fixed
- `CrossEdgeStore::strengthen` — one-pass override, eliminates redundant HashMap lookup

### Performance
- `CrossEdgeStore::targets()`/`sources()` return `impl Iterator` (zero Vec alloc); 54× speedup on `cross_propagate_soft` at 10k edges
- `compute_scores` per-tick Vec eliminated; 2–4% improvement on bench

### Documentation
- `docs/decisions/0.4.0/`: 8 decision docs (Wave 3: activation fn, forward index, scores scratch, merge-similar, kernel maintain, modal maintain; Wave 4: per-modality-class-registry, class-alignment)


## [0.4.0] — 2026-08-11

### Added
- `ActivationFn` enum in `sokm-kernel` — `Gaussian` (default) or `Compact` (Hoya Eq 3.9, no `exp()`); set via `KernelConfig::activation_fn`; available on all modalities
- `Modality` trait, `ModalInput`, `ModalityReport` in `sokm` — foundational behavioral contract for any modality implementation; `Modality: Send + Sync`
- `ConfiguredModality<S,K>` in `sokm-kernel`; `EmotionalConfiguredModality<S,K,P>` in `sokm-emotion`; `ConfiguredGestaltModality` in `sokm-multimodal` — `Modality` adapters
- `impl Modality for EmotionalKernelGraph` — direct `Modality` implementation using `emotion.optimal` as `e_target`
- `ModalNetwork` in `sokm-multimodal` — N-modality directed topology, two-phase tick, `recall`/`recall_path`, `compact`
- `ModalNetworkBuilder` — reconstruction builder; `build()` → `Result<ModalNetwork, NetworkBuildError>` (`#[must_use]`); `build_with_ontology()` → `Result<(ModalNetwork, NetworkOntology), NetworkBuildError>`
- `NetworkTickReport` — `modalities: Vec<ModalityReport>`, `cross_strengthened`, `cross_pruned`, `newly_labelled`
- `KernelTickParams` — groups `current_tick`, `sokm_cfg`, `kernel_cfg`, `decay` into a single struct; `KernelGraph::tick` takes `&KernelTickParams`
- `DecayMode::Freeze` — inference-time read-only tick: `sokm::tick` returns immediately with `strengthened=0`, `pruned=0`; no edge mutations
- `ClassRegistry`, `ModalityDescriptor`, `NetworkOntology` in `sokm` — advisory class-name layer, serialisable independently of the network
- `GestaltKernelGraph::dim1()` / `dim2()` — read-only accessors; fields made `pub(crate)` with invariant comment
- `GestaltKernelGraph::compact_with_map()` — returns `(map1, map2)` index remappings
- `DefaultKernelStore::touch` — high-water mark semantics: `last_activated` only advances forward, backward ticks silently ignored
- `KernelConfig::validate()` — rejects `p1_kernel: Some(0)` with typed `InvalidP1Kernel` error
- `SparseEdgeStore::compact` — handles `pending_not_empty` path correctly
- Examples: `modal_network.rs`, `taxonomy.rs`, `ontology.rs`, `convergence.rs`, `compact_lifecycle.rs`, `kernel_count.rs`, `memory_footprint.rs`

### Fixed
- `top_n`, `recall_from`, `recall`, `recall_path`: `partial_cmp` → `f64::total_cmp` — deterministic sort, correct NaN handling
- `EmotionalGraphConfig::validate()` delegates to `SokmConfig::validate()` and `KernelConfig::validate()`
- `KernelGraph::tick`: `activated_kernel` fallback to 0 guarded by `debug_assert!`
- `DefaultKernelStore::touch`: backward-time tick no longer decreases `last_activated` — fixes spurious extinction

### Changed (breaking)
- `compute_scores(store, x, cfg)` — gains `cfg: &KernelConfig` param (breaking)
- `max_activation(store, x, cfg)` — gains `cfg: &KernelConfig` param (breaking)
- `KernelGraph::propagate_soft(x, kernel_cfg, sokm_cfg)` — gains `kernel_cfg: &KernelConfig` param (breaking)
- `GestaltKernelGraph::score(x, kernel_cfg)` — gains `kernel_cfg: &KernelConfig` param (breaking)
- serde promoted to unconditional dependency across all four crates — remove `features = ["serde"]` from `Cargo.toml`; 43 `cfg_attr` guards removed from source
- `KernelConfig::p1_kernel: u64` (sentinel `u64::MAX`) → `Option<u64>` (`None` = disabled)
- `KernelConfig::label_inherit_threshold: u32` (sentinel `u32::MAX`) → `Option<u32>` (`None` = disabled)
- `CrossSokmConfig::p1: u64` (sentinel `u64::MAX`) → `Option<u64>` (`None` = disabled)
- `GestaltKernelGraph` owns `dim1`/`dim2` — passed at construction; `GestaltConfig` no longer contains them and derives `Default`
- `GestaltKernelGraph::tick` takes single `x: &[f64]` split at `dim1` internally
- `GestaltKernelGraph::recall_from_modal1` / `recall_from_modal2` replace the old unified `recall_from(x, src, cfg)`
- `impl Modality for GestaltKernelGraph` removed — use `ConfiguredGestaltModality`
- `CrossEdgeStore`: `weights` + `ticks` merged into `edges: HashMap<(usize,usize),(f64,u64)>` — serde format incompatible with 0.3.x
- `CrossConfigError::InvalidDim1` and `InvalidDim2` variants removed
- `ModalInput.tick` renamed to `ModalInput.event_time`; `ModalityReport` gains `event_time: u64`
- `NetworkTickReport` derives `Clone`; `EmotionConfigError` is `#[non_exhaustive]`; `Sokm`/`Kernel` variants added
- `Modality` and `GlobalEmotionPolicy` gain `Send + Sync` supertraits

### Documentation
- `docs/decisions/0.4.0/`: 6 decision docs covering v0.4.0 architectural decisions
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
