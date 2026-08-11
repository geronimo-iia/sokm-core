# Decisions

Architectural decisions and their rationale, grouped by release.

This file covers decisions intrinsic to the `sokm`, `sokm-kernel`, `sokm-emotion`, and
`sokm-multimodal` crates. Decisions for upper layers (memory, store, encoder, MCP) are out of
scope for this repo.

## v0.4.0 — 2026-07-31 / 2026-08-11

### Architecture

| Decision | Summary |
| -------- | ------- |
| [modality-trait-in-sokm](0.4.0/modality-trait-in-sokm.md) | `Modality` trait lives in `sokm` — foundational boundary, no new deps, no cycle |
| [emotional-configured-modality](0.4.0/emotional-configured-modality.md) | `EmotionalConfiguredModality` adapter — `e_target` stays call-time for phase-driven variation |
| [gestalt-design](0.4.0/gestalt-design.md) | dims owned by graph, single input split internally, `ConfiguredGestaltModality` as the correct `Modality` adapter |
| [modal-input-event-time](0.4.0/modal-input-event-time.md) | `ModalInput.tick` → `event_time`; `ModalityReport.event_time` echoed from input — self-contained record for composition layer |
| [modal-network](0.4.0/modal-network.md) | `ModalNetwork` in `sokm-multimodal` — N-modality directed topology, two-phase tick, `ModalNetworkBuilder` for reconstruction; no serde on the network itself |
| [class-taxonomy-ontology](0.4.0/class-taxonomy-ontology.md) | `ClassRegistry`, `ModalityDescriptor`, `NetworkOntology` in `sokm` — advisory name layer; all types zero-dep on `sokm-multimodal`; `ModalityReport` gains `#[non_exhaustive]` + constructor |
| [newly-labelled-event-surface](0.4.0/newly-labelled-event-surface.md) | `KernelTickReport::newly_labelled` changed from `usize` to `Vec<(usize, u32)>`; propagated through `ModalityReport` and `NetworkTickReport` |
| [kernel-tick-params](0.4.0/kernel-tick-params.md) | `KernelTickParams` groups the 4 constant-per-loop params; `class` stays a direct arg — different lifecycle |
| [redundant-compute-scores](0.4.0/redundant-compute-scores.md) | Drop two O(N·D) `compute_scores` calls in `GestaltKernelGraph::tick`; use `r1.scores`/`r2.scores` with grown-kernel guard |
| [gestalt-field-encapsulation](0.4.0/gestalt-field-encapsulation.md) | `modal1`/`modal2`/`cross` made `pub(crate)`; read-only accessors added; `compact_with_map` eliminates duplicated compact sequence |
| [builder-result-pattern](0.4.0/builder-result-pattern.md) | `ModalNetworkBuilder::build()` → `Result<ModalNetwork, NetworkBuildError>` — typed error instead of panic on misconfiguration |
| [sentinel-to-option](0.4.0/sentinel-to-option.md) | `p1_kernel`, `label_inherit_threshold`, `CrossSokmConfig::p1` → `Option<T>` — sentinels removed, intent explicit |
| [send-sync-bounds](0.4.0/send-sync-bounds.md) | `Modality` and `GlobalEmotionPolicy` gain `Send + Sync` supertraits — `Box<dyn Modality>` is thread-safe |
| [serde-hard-dep](0.4.0/serde-hard-dep.md) | serde promoted to unconditional dependency across all four crates — 43 `cfg_attr` guards removed |
| [touch-high-water-mark](0.4.0/touch-high-water-mark.md) | `DefaultKernelStore::touch` uses high-water mark — non-monotonic ticks cannot decrease `last_activated` |
| [decay-mode-freeze](0.4.0/decay-mode-freeze.md) | `DecayMode::Freeze` — inference-time read-only tick; early return with zero strengthen/prune |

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
