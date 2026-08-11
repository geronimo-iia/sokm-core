# Roadmap

**Last updated:** 2026-08-11

The goal is an agent memory system where associative learning is engineered, not
improvised. `sokm-core` is the foundation. This document maps the path from where
we are to where we are going.


## Where we are (v0.4.0 — develop)

`sokm-core` implements the two lowest layers of Hoya's system faithfully:

- `sokm` — Hebbian link mechanics: decay, strengthen, prune, propagate; `Modality` trait, `ModalInput`, `ModalityReport`
- `sokm-kernel` — kernel units, activation, growth, STM; `ConfiguredModality` adapter
- `sokm-emotion` — per-kernel emotion variables, global state, attentive condition; `EmotionalConfiguredModality` adapter
- `sokm-multimodal` — `GestaltKernelGraph` (two-modality Gestalt K³) + `ModalNetwork` (N-modality, arbitrary directed topology)

Four `Modality` adapters exist: `ConfiguredModality`, `ConfiguredGestaltModality`,
`EmotionalConfiguredModality`. `ModalNetworkBuilder` handles reconstruction.

A professional code review was conducted on 2026-08-04. Findings triaged into
Tier 1 (quick fixes, planned) and Tier 2 (improvement docs written, no plan yet).
Full review: `.claude/review-2026-08-04.md`


## Step 3 — Review corrections

**Status:** Track A done ✓  
**Plan:** `.claude/plans/2026-08-04-tier1-quick-fixes.md`  
**Execution status:** `.claude/plans/2026-08-06-tier1-quick-fixes-status.md`  
**Improvement docs:** `docs/improvements/`  
**Depends on:** nothing (independent of Steps 4–7)

Two tracks in parallel:

### Track A — Tier 1 quick fixes ✓ DONE

Completed 2026-08-06 on branch `fix/tier1-quick-fixes`. 3 commits, 429 tests passing.

| Fix | Commit |
|-----|--------|
| `total_cmp` in all sort calls + `activated_kernel` `debug_assert!` + `NetworkTickReport Clone` | `c5407ef` |
| `EmotionalGraphConfig::validate()` delegates to sub-configs + 3 tests + `docs/algorithm.md` | `00d8599` |
| CHANGELOG update | `bad51b4` |

Deviation: `#[derive(Default)]` added to `EmotionalGraphConfig` (required for tests, safe, non-breaking).

### Track B — Tier 2 improvements (one improvement doc per item, no plan yet)

Each item has a doc in `docs/improvements/`. Implement in sequence below — each
wave can start when the previous wave is merged.

**Wave 1 — correctness (blocks Step 4 tick path)**

| ID | Item | Doc / ref |
|----|------|-----------|
| B1 | ✓ DONE — Redundant `compute_scores` already fixed (r1.scores used directly) | — |
| B2 | ✓ DONE — `dim1`/`dim2` → `pub(crate)` + accessors added, invariant comment fixed | — |
| B3 | ✓ DONE — `build() -> Result<ModalNetwork, NetworkBuildError>`, typed error, #[must_use] | — |
| B4 | ✓ DONE — `InvalidP1Kernel` variant + guard + test in `config.rs` | — |
| B5 | ✓ DONE — `last_event_time` invariant doc + debug backward-time test | — |
| B6 | ✓ DONE — CSR+pending disjoint `debug_assert!` + invariant doc + test in `sparse.rs` | — |
| B7 | ✓ DONE — `p1_kernel`, `label_inherit_threshold`, `CrossSokmConfig::p1` → `Option<T>` | — |
| B8 | ✓ DONE — `Send+Sync` supertraits on `Modality`/`GlobalEmotionPolicy` + `assert_impl_all!` on 4 types | — |
| B9 | ✓ DONE — dual-graph `DecayMode::Skip` comparison test (`w_skip >= w_apply`) | — |
| B10 | ✓ DONE — `touch` high-water mark fix + backward-tick extinction safety test | — |
| B10b | ✓ DONE — `DecayMode::Freeze` — inference-time read-only tick (breaking: new match arm) | `decay-mode-freeze.md` |

**Wave 2 — test coverage (can overlap Wave 1 tail)**

| ID | Item | Doc / ref |
|----|------|-----------|
| B11 | `ModalNetwork::compact` correctness test | `test-coverage-gaps.md` §1 |
| B12 | `SparseEdgeStore::compact` with pending-not-empty test | `test-coverage-gaps.md` §2 |
| B13 | Property-based tests (`proptest`) | `test-coverage-gaps.md` §5, `sota/improvement-backlog.md` EV-3 |
| B14 | Isolated op bench harness (criterion + samply) | `test-coverage-gaps.md` §6, `.claude/note-no-benchmark-no-large-scale.md` |

**Wave 3 — algorithm (requires bench harness from B14)**

| ID | Item | Doc / ref |
|----|------|-----------|
| B15 | Activation function selection (`Gaussian` / `Compact`) | `plans/2026-08-08-activation-fn-selection.md` |
| B16 | `CrossEdgeStore::strengthen` one-pass optimization | `cross-edge-store-strengthen-one-pass.md` |
| B17 | Per-tick HashMap scratch buffer in propagation | `propagation-scratch-buffer.md` |
| B18 | `CrossEdgeStore` weight+tick map merge | `cross-edge-store-merge.md` |
| B19 | Importance-weighted extinction (EWC-inspired) | `sota/improvement-backlog.md` AF-1 |
| B25 | `KernelGraph::merge_similar` — collapse over-fragmented kernels | `sota/kernel-merge-and-sketch-insertion.md` §Part 1 |

**Wave 4 — API / ergonomics (independent, low risk)**

| ID | Item | Doc / ref |
|----|------|-----------|
| B20 | ✓ DONE — `KernelTickParams` struct, all call sites migrated | — |
| B21 | Class alignment metadata (`KernelLabel`) | `2026-08-04-class-alignment.md` |

**Wave 5 — storage + scale (requires B14 baseline + B15–B19 merged)**

| ID | Item | Doc / ref |
|----|------|-----------|
| B22 | mmap inference representation (`MmapKernelStore`, `CsrEdgeStore`) | `mmap-memory-representation.md` |
| B23 | Cross-modal retrieval benchmark (R@K, MedR, MRR) | `sota/cross-modal-evaluation.md`, `sota/improvement-backlog.md` EV-1 |
| B24 | Extinction min-heap (O(K·log N)) | `sota/improvement-backlog.md` PF-2 |
| B26 | SIMD-accelerated kernel search (turbovec / LLVM auto-vec) | `sota/kernel-merge-and-sketch-insertion.md` §Part 2 |

**Analysis (no code, any time)**

| ID | Item | Doc / ref |
|----|------|-----------|
| AN-1 | Kernel capacity curve vs σ / θ_k (Hopfield bound) | `sota/improvement-backlog.md` AF-2 |
| AN-2 | ✓ DONE — Approximation error bound for growth rule | `docs/theory.md`, `sota/regret-bound-analysis.md` |
| AN-3 | Rank analysis of `CrossEdgeStore` (SVD diagnostic) | `sota/tensor-product-representations.md` §"rank analysis" |


## Step 4 — async binding extension

**Status:** thinking document  
**Notes:** `.claude/note-async-binding-agent-extension.md`  
**Depends on:** Step 3 Tier 1 done; Step 3 Tier 2 high-priority items done

The synchronous model breaks in streaming: co-occurrence is rare and asynchronous.
The fix is a `ModalActivationState` per modality — a recency buffer of recent
activations with a temporal window W. Cross-strengthen fires when two modalities
have both activated within W, not just on the same tick.

The synchronous `tick` becomes a special case where W=0. The async extension adds
`tick_modality(idx, x, input)` alongside it.

Window W is a new parameter — per-network or per-edge. It models the agent's
attentional span: how long does a perception remain available for binding?


## Step 5 — `sokm-agent-network`: event-driven, dynamic topology

**Status:** intent document  
**Design:** `.claude/design/design-sokm-agent-network.md`  
**Depends on:** Step 4

Inverts the control flow. Modalities emit `ActivationEvent`. A network observer
agent receives events, detects temporal co-activation, maintains cross edges.
Agents are built and destroyed dynamically — `ModalityId` is stable, not a `usize`
index.

Open questions remain: temporal window semantics (symmetric vs causal), agent
replacement policy, backpressure, distributed clock synchronisation.
Not designed in detail yet. Do not implement before Step 4 is validated.


## Step 6 — HA-GRNN gaps

**Status:** gap analysis complete  
**Design:** `.claude/design/design-sokm-ha-grnn-gaps.md`  
**Depends on:** Step 5 for gaps 1–4; Gap 5 can go anytime (one-liner in `sokm-kernel`)

Seven gaps documented against Hoya's full system. The implementable ones:

| Gap | What | Crate |
|-----|------|-------|
| 1 | Output combiner `o_NET = max(v_i · o_LTMi)` | `sokm-ha` |
| 2 | Multi-layer LTM structure (LTM1/LTM2/LTM3) | `sokm-ha` |
| 3 | Phase 3 self-evolution — `phase3_pass()` | `sokm-ha` |
| 4 | 5-phase training scheduler | `sokm-ha` |
| 5 | Attention level Eq 9.1 — one-liner on `Stm` | `sokm-kernel` |

Gaps 6 (M-SSP sensation) and 7 (emotion→action) require design decisions beyond
what Hoya specifies. Not blocked, but not straightforward.


## Dependency order

```
sokm-core v0.4.0 (Steps 1+2 done)
  └── Step 3A: Tier 1 quick fixes  ✓ DONE (2026-08-06)
  └── Step 3B Wave 1: correctness + type safety (B1–B10)
        └── Step 3B Wave 2: test coverage (B11–B14)  ← bench harness gates Wave 3
              └── Step 3B Wave 3: algorithm improvements (B15–B19)
                    └── Step 3B Wave 5: mmap storage (B22–B24)
              └── Step 3B Wave 4: API ergonomics (B20–B21)  ← parallel with Wave 3
        └── Step 4: async binding extension (temporal window W)
              └── Step 5: sokm-agent-network
                    └── Step 6: sokm-ha (HA-GRNN gaps 1–4)

Step 6 Gap 5 (attention level Eq 9.1) — unblocked, can go anytime
Analysis items (AN-1/2/3) — unblocked, no code changes
```


## What is explicitly deferred

- `reconstruct()` on `Modality` trait — `.claude/note-reconstruct-deferred.md`
- Quantization (int8/int4) — wrong bottleneck; `.claude/note-quantization-deferred.md`
- M-SSP sensation module (Gap 6) — basis learning unspecified by Hoya
- Emotion→action mapping (Gap 7) — application-specific, no formula
- Sigma adaptation (Hoya Step 2.2 / Eq 3.9) — requires design decision on adaptation rule
- `ModalNetwork` serialization via type registry — `typetag` not introduced by design
- HRR as primary binding mechanism — online Hebbian update incompatible; revisit at >5k kernels
- SVD compression of `CrossEdgeStore` — pending rank analysis (AN-3) and real training data
- CLS replay / theta replay consolidation — Step 6 LTM1/2/3 must exist first
- ART stability theorem proof for sokm — pure analysis; no timeline
