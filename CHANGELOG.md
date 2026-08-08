# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `Modality` trait, `ModalInput`, `ModalityReport` in `sokm` — foundational behavioral contract for any modality implementation
- `ConfiguredModality<S,K>` in `sokm-kernel` — adapter implementing `Modality` for `KernelGraph` with stored config
- `impl Modality for EmotionalKernelGraph` in `sokm-emotion` — direct implementation using `emotion.optimal` as `e_target`
- `EmotionalConfiguredModality<S,K,P>` in `sokm-emotion` — adapter with mutable `e_target` for phase-driven variation (Hoya HA-GRNN training phases)
- `GestaltKernelGraph::tick` takes single `x: &[f64]` split at `self.dim1` internally — breaking change
- `GestaltKernelGraph::recall_from(x, src, cfg)` replaces `recall_from_modal1` / `recall_from_modal2` — `src=0` scores modal1 and propagates to modal2, `src=1` scores modal2 and propagates to modal1
- `ConfiguredGestaltModality` in `sokm-multimodal` — adapter implementing `Modality` for `GestaltKernelGraph` with stored `GestaltConfig`
- `docs/decisions/0.4.0/`: three decision docs — `modality-trait-in-sokm`, `emotional-configured-modality`, `gestalt-design`
- `ModalNetwork` in `sokm-multimodal` — synchronous N-modality cross-modal network with arbitrary directed topology; two-phase tick (all modalities first, cross-strengthen after); `recall` and `recall_path` for single- and multi-hop retrieval; `compact` reindexes all cross edges
- `ModalNetworkBuilder` in `sokm-multimodal` — reconstruction builder for deserialized components (each modality serialises independently; network is not `Serialize`)
- `NetworkTickReport` — per-tick summary: one `ModalityReport` per modality, `cross_strengthened`, `cross_pruned`
- Example `modal_network.rs` — three-modality star topology: training, direct recall, two-hop recall, compact

### Fixed
- `top_n`, `recall_from`, `recall`, `recall_path`: `partial_cmp` → `f64::total_cmp` — deterministic sort, correct NaN handling
- `EmotionalGraphConfig::validate()` now delegates to `SokmConfig::validate()` and `KernelConfig::validate()`
- `KernelGraph::tick`: `activated_kernel` fallback to 0 guarded by `debug_assert!`

### Changed
- `CrossEdgeStore` internal storage: `weights` + `ticks` fields merged into `edges: HashMap<(usize,usize),(f64,u64)>` — halves HashMap overhead on training path; serde representation is incompatible with 0.3.x serialised data (breaking)
- `NetworkTickReport` now derives `Clone`
- `EmotionConfigError` is now `#[non_exhaustive]`; added `Sokm` and `Kernel` variants
- `sokm-kernel/src/lib.rs`: removed "for direct ECS use" wording from re-export comments
- `GestaltKernelGraph` now owns `dim1: usize` and `dim2: usize` — passed at construction, not per-tick — breaking change
- `GestaltConfig` no longer contains `dim1`/`dim2`; derives `Default`
- `CrossConfigError::InvalidDim1` and `InvalidDim2` variants removed
- `impl Modality for GestaltKernelGraph` removed — replaced by `ConfiguredGestaltModality`; `score()` and `kernel_class()` promoted to struct methods
- `ModalInput.tick` renamed to `ModalInput.event_time` — signals temporal coordinate, not internal counter — breaking change
- `ModalityReport` gains `event_time: u64` echoed from input — self-contained record for the composition layer

### Documentation
- `docs/algorithm.md`: Eq 4.7 intra-modal strengthen marked `[EXTENSION]`; cross-modal fixed-delta asymmetry documented
- `docs/invariants.md`: Invariant #12 — birth-tick emotion lag (already present)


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
