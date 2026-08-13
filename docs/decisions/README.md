# Decisions

Architectural decisions and their rationale, grouped by release.

This file covers decisions intrinsic to the `sokm`, `sokm-kernel`, `sokm-emotion`, and
`sokm-multimodal` crates. Decisions for upper layers (memory, store, encoder, MCP) are out of
scope for this repo.

## v0.4.0 — 2026-07-31 / 2026-08-12

### Architecture

| Decision | Summary |
| -------- | ------- |
| [modality-contract](0.4.0/modality-contract.md) | `Modality` in `sokm`, `event_time` rename, `newly_labelled` surface, `Send+Sync` supertraits, serde hard dep |
| [gestalt](0.4.0/gestalt.md) | dims owned by graph, field encapsulation (`pub(crate)`), drop redundant `compute_scores` |
| [kernel-layer](0.4.0/kernel-layer.md) | `KernelTickParams`, sentinel→`Option<T>`, `touch` high-water mark, `DecayMode::Freeze` |
| [modal-network](0.4.0/modal-network.md) | `ModalNetwork` N-modality directed topology, two-phase tick, `build()`→`Result`, no serde on the network itself |
| [emotional-configured-modality](0.4.0/emotional-configured-modality.md) | `EmotionalConfiguredModality` adapter — `e_target` stays call-time for phase-driven variation |
| [class-taxonomy-ontology](0.4.0/class-taxonomy-ontology.md) | `ClassRegistry`, `ModalityDescriptor`, `NetworkOntology` in `sokm` — advisory name layer |
| [per-modality-class-registry](0.4.0/per-modality-class-registry.md) | `NetworkOntology.classes` → `Vec<ClassRegistry>`; `classes_for`/`classes_for_mut` accessors |
| [modal-maintain](0.4.0/modal-maintain.md) | `Modality::maintain` trait method; `ModalNetwork::maintain` reindexes all cross edges |
| [kernel-maintain](0.4.0/kernel-maintain.md) | `maintain`/`maintain_with_map` — caller-driven lifecycle; composed M1∘M2 index map |
| [merge-similar](0.4.0/merge-similar.md) | Greedy O(n²) kernel consolidation; weighted-centroid merge rule; `compact_with_map` once after all merges |
| [importance-weighted-extinction](0.4.0/importance-weighted-extinction.md) | Forgetron-inspired importance score replaces age-only extinction; cross-edge hints injected via `compact_with_importance` hook on `Modality` trait |
| [adaptive-sigma-update](0.4.0/adaptive-sigma-update.md) | Hoya §3.4 EMA σ update — opt-in via `sigma_lr: Option<f64>`; best-match kernel only; `!grew` guard; in-place SIMD cache update |

### Versioning

| Decision | Summary |
| -------- | ------- |
| [versioning-policy](0.4.0/versioning-policy.md) | No `#[non_exhaustive]` before 1.0; semver minor bump for any public type change; policy replaces compiler enforcement |

### Performance

| Decision | Summary |
| -------- | ------- |
| [activation-fn-enum](0.4.0/activation-fn-enum.md) | `ActivationFn::Compact` removes `exp()` from hot path; Gaussian remains default |
| [cross-edge-forward-index](0.4.0/cross-edge-forward-index.md) | Forward index on `CrossEdgeStore`; `targets()`/`sources()` → `impl Iterator`; 54× speedup at 10k edges |
| [scores-scratch-buffer](0.4.0/scores-scratch-buffer.md) | `scores_scratch` on `KernelGraph`; `compute_scores_into` no-alloc; single clone per tick |

## v0.3.0 — 2026-07-30

### Performance

| Decision | Summary |
| -------- | ------- |
| [sources-reverse-index](0.3.0/sources-reverse-index.md) | `CrossEdgeStore::sources()` O(1) via reverse HashMap — forward and reverse recall now symmetric |
| [simd-not-recommended](0.3.0/simd-not-recommended.md) | SIMD feature regresses `gestalt_tick` 10–23%; LLVM auto-vectorises the Gaussian loop at -O3 already |

### Architecture

| Decision | Summary |
| -------- | ------- |
| [multimodal-integration](0.3.0/multimodal-integration.md) | Gestalt K³ integrated as `sokm-multimodal`; two modalities coupled via `CrossEdgeStore` |
| [two-modality-scope](0.3.0/two-modality-scope.md) | Two modalities is the Hoya spec, not a limitation — zero-overhead concrete type, fully validated |
| [compact-call-timing](0.3.0/compact-call-timing.md) | `compact()` valid only between ticks; kernel indices invalidated; cost scales with survivors not total |

## v0.2.0 — 2026-07-30

### Architecture

| Decision | Summary |
| -------- | ------- |
| [configured-emotional-tick-report](0.2.0/configured-emotional-tick-report.md) | `DefaultEmotionalGraph` stores config internally; `tick` returns `salience_scores` in report — empty when alpha==0.0, zero allocation |

## v0.1.0 — 2026-07-22

### Numerics

| Decision | Summary |
| -------- | ------- |
| [float-type-f64](0.1.0/float-type-f64.md) | f64 everywhere — propagation chains accumulate rounding error; bottleneck is arithmetic not memory |

### Data Structures

| Decision | Summary |
| -------- | ------- |
| [default-kernel-store](0.1.0/default-kernel-store.md) | DefaultKernelStore only — SoaKernelStore was 1.07× faster, within noise; bottleneck is FPU not layout |

### Algorithm Fidelity

| Decision | Summary |
| -------- | ------- |
| [growth-rule](0.1.0/growth-rule.md) | Full Step 2.1 growth check in tick; should_grow_direct exported but never used inside tick |
| [propagation-summation](0.1.0/propagation-summation.md) | Summation Eq 4.3 not max; binary form for construction, soft form for recall |
| [stm-eviction](0.1.0/stm-eviction.md) | Min excitation count ε per p.164 — not LIFO |

### Architecture

| Decision | Summary |
| -------- | ------- |
| [link-lifecycle](0.1.0/link-lifecycle.md) | decay/prune/scale_all are three separate operations — exponential decay, two-phase prune, scale_all pure multiply |
| [class-semantics](0.1.0/class-semantics.md) | sokm class-agnostic; class filtering in KernelGraph::tick; require_class_match = true by default |
