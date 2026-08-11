# sokm-core — Improvement Backlog

Synthesized from `docs/sota/`, `docs/improvements/`, `.claude/` notes, and `review-2026-08-04.md`.
Each item: source, challenge/question, implementation direction.

Last updated: 2026-08-11

---

## Priority legend

- **P0** — blocks roadmap step or known correctness gap
- **P1** — high ROI, no major unknowns
- **P2** — medium ROI, needs profiling or design decision
- **P3** — long-term / research-grade

---

## Already planned (do not re-plan)

| ID | Item | Plan file |
|----|------|-----------|
| ACT | Activation function selection (`Gaussian` vs `Compact`) | `plans/2026-08-08-activation-fn-selection.md` |

---

## Algorithm fidelity

### AF-1 — Importance-weighted extinction (EWC-inspired)
**P2**
**Source:** `docs/sota/continual-learning.md` §"From EWC", `docs/sota/online-kernel-methods.md` §"importance-weighted extinction improvement"
**Challenge:** Current extinction uses only age (`p1_kernel` ticks since last fire). Fisher/EWC shows importance should weight recency — a kernel activated many times long ago is more important than one activated once recently.
**Direction:** Replace last-activated age with a per-kernel importance score `I_k = Σ activations / age`. Extinct when `I_k < threshold`. Threshold replaces `p1_kernel`. Regret bound from Forgetron literature still applies.
**Question:** Does importance-weighted extinction measurably improve R@K on the planned benchmark? Benchmark (test-coverage gap #6) must exist first.

### AF-2 — Kernel capacity analysis (Hopfield bound)
**P2**
**Source:** `docs/sota/modern-hopfield-networks.md` §"capacity analysis"
**Challenge:** Modern Hopfield capacity is `O(exp(D))` for β→∞ (softmax retrieval). sokm uses Gaussian kernels with finite σ — effective capacity is lower and σ-dependent. No capacity analysis exists for sokm.
**Direction:** Derive or empirically measure max distinct patterns (recall rate > 90%) as a function of D, σ, and θ_k. Publish as a benchmark. Guides `theta_k` selection.
**Question:** What is sokm's actual capacity curve? Does it scale better or worse than a Hopfield network of the same parameter count?

### AF-3 — Convergence bound for growth rule
**P3**
**Source:** `docs/sota/online-kernel-methods.md` §"What the convergence literature says"
**Challenge:** Kivinen et al. give `O(√T)` regret for online kernel learners. sokm's growth rule (`score < theta_k` → grow) is a budget kernel method, but no regret bound is stated in the codebase.
**Direction:** Map sokm's growth+extinction cycle to Forgetron framework. State the regret bound explicitly in `AGENTS.md`. Gives principled guidance for `p1_kernel` defaults.
**No code changes required** — analysis only, document result.

### AF-4 — Temporal window W for async binding
**P1** (blocks Step 4)
**Source:** `docs/sota/binding-problem.md` §"implications for roadmap", `.claude/note-async-binding-agent-extension.md`
**Challenge:** Binding (cross-modal Hebbian strengthen) currently requires co-activation within W=1 tick (same tick). Agents produce asynchronous inputs — images arrive before labels; sensor readings stagger. Fries' "communication through coherence" model: W=3–5 ticks (loose binding) vs W=1 (strict).
**Direction:** Add `binding_window: u64` to `ModalNetworkConfig`. Cross-edge strengthen fires if both modalities activated within last `binding_window` ticks. Start W=3, measure R@K.
**Question:** What W maximises R@K without false bindings? Likely task-dependent.

### AF-5 — CLS replay / theta replay consolidation
**P3**
**Source:** `docs/sota/complementary-learning-systems.md` §"What CLS predicts that sokm does not yet implement"
**Challenge:** CLS theory: hippocampus (STM in sokm) consolidates to neocortex (LTM) via replay during sleep/rest. sokm has STM blending but no explicit replay loop.
**Direction:** Post-tick replay: after N ticks, replay top-K high-weight STM patterns through the LTM kernel graph. Strengthens LTM pathways for frequently seen patterns. Maps to HA-GRNN multi-layer structure in Step 6.
**Prerequisite:** Step 6 LTM1/LTM2/LTM3 architecture must exist.

### AF-6 — ART stability theorem / resonance proof
**P3**
**Source:** `docs/sota/adaptive-resonance-theory.md` §"ART's stability theorem — what sokm lacks"
**Challenge:** ART has a formal proof that the vigilance parameter θ guarantees stability-plasticity balance. sokm's `theta_k` plays the same role but has no analogous proof. The proof would bound worst-case kernel proliferation.
**Direction:** Analysis-only. Attempt to prove or disprove: for fixed `theta_k` and bounded input distribution, sokm kernel count converges to a finite steady state.

---

## Storage representation

### ST-1 — mmap inference representation
**P1**
**Source:** `docs/improvements/mmap-memory-representation.md`
**Challenge:** Current heap-backed `Vec<f64>` / `HashMap` stores load fully into memory. At 10k+ kernels × 512D, this is 40+ MB just for kernels — not a bottleneck yet but a hard ceiling for production deployment.
**Direction (two-phase design):**
- Training: keep `HashEdgeStore`, `DefaultKernelStore` (heap)
- After training: `compact()` → `write_flat()` → `model.sokm` binary file
- Inference: `MmapKernelStore`, `CsrEdgeStore`, `MmapCrossStore` — zero-copy read-only
- `f32` for edge weights (Hebbian weights bounded by `w_max`, f32 precision sufficient, halves storage)

**Open question / challenge — mmap for inference only or also training?**
The doc proposes mmap *only* for inference. Arguments for training-time mmap:
- Large datasets (>1M ticks) exhaust heap even during training
- OS-level page eviction handles working set implicitly

Arguments against:
- Training inserts/deletes kernels constantly — `MmapKernelStore` is read-only
- `HashEdgeStore` needs hash table, incompatible with flat CSR
- Complexity: two separate code paths for the same trait

**Verdict so far (doc):** mmap only for inference is the right scope for now. Revisit if training memory becomes a measured bottleneck.

**Prerequisite:** bench harness (test-coverage gap #6, note-no-benchmark) must establish baseline before this change.

### ST-2 — CrossEdgeStore weight+tick merge
**P2**
**Source:** `review-2026-08-04.md` §4 Performance
**Challenge:** `CrossEdgeStore` has three `HashMap`s: `weights`, `ticks`, `reverse`. Each lookup hits three maps. Merging `weights`+`ticks` → `HashMap<(usize,usize), (f64, u64)>` halves per-op overhead.
**Direction:** Mechanical merge. Serde compat must be verified — serialized format changes.
**Question:** Does this regress deserialization of existing model files? Only matters if sokm-rs already ships serialized models.

### ST-3 — SVD compression of CrossEdgeStore
**P3**
**Source:** `docs/sota/tensor-product-representations.md` §"Compressed cross-edge store via SVD"
**Challenge:** Cross-edge matrix is a sparse tensor product (Smolensky 1990). If effective rank << min(|modal1|, |modal2|), SVD compression can reduce storage by 10–100×.
**Direction (post Step 4):**
1. Rank analysis tool: after training compute SVD of cross-edge matrix, report effective rank
2. If rank << matrix dimension: store top-K singular vectors instead of full sparse map
3. Inference: reconstruct approximation on demand

**Question:** Is the cross-edge matrix low-rank in practice? Only measurable after a real training run with the benchmark harness.

### ST-4 — Holographic reduced representations (long-term)
**P3**
**Source:** `docs/sota/tensor-product-representations.md` §"holographic reduced representations as an alternative"
**Challenge:** At >5k kernels per modality, O(N²) CrossEdgeStore is a memory bottleneck (~200MB at 5k×5k×8 bytes). HRRs encode all role-filler bindings in a single D-dimensional vector with O(D) storage.
**Direction:** Research-grade. Requires redesigning the cross-modal binding mechanism. Not compatible with current incremental Hebbian update without significant reformulation.

---

## Performance

### PF-1 — Propagation scratch buffer
**P1**
**Source:** `docs/improvements/propagation-scratch-buffer.md`, `review-2026-08-04.md` §4
**Challenge:** `cross_propagate_soft` and `propagate` allocate `HashMap::new()` every tick. At 1kHz tick rate this is ~1k heap allocations/sec just for scratch.
**Direction:** Option B (doc) — `ModalNetwork` owns `Vec<HashMap<usize, f64>>` scratch buffers, reused across ticks. Zero API change for callers.
**Prerequisite:** Profile confirms this is measurable (note-no-benchmark §"profiling results" shows it's suspected but not confirmed).

### PF-2 — Extinction min-heap
**P2**
**Source:** `review-2026-08-04.md` §4 Performance
**Challenge:** Extinction check iterates all N kernels every tick — O(N) per tick even if nothing is extinct. At 10k kernels this is 10k comparisons/tick.
**Direction:** Min-heap of `(last_activated + p1_kernel, kernel_idx)`. On kernel activation, push updated entry. On tick, pop expired entries. O(K·log N) where K = extinct count per tick.
**Question:** At what N does the O(N) scan become a measured bottleneck? Profile first.

### PF-3 — CrossEdgeStore strengthen one-pass
**P1**
**Source:** `docs/improvements/cross-edge-store-strengthen-one-pass.md`
**Challenge:** `strengthen()` makes multiple passes over the same cross-edge entries.
**Direction:** Single-pass accumulation. Scope is narrow, condition and notes documented.

---

## Correctness / type safety

### CS-1 — Sentinel values → `Option<T>`
**P1**
**Source:** `docs/improvements/rust-idioms-sentinel-send-sync.md` §Problem 1
**Challenge:** Disabled flags use sentinel values (e.g. `u64::MAX` for `p1_kernel`). Sentinel semantics are invisible in the type and can silently pass through arithmetic.
**Direction:** Replace with `Option<u64>` (or newtype with `Disabled` variant). Breaking API change acceptable in 0.4.0 window.

### CS-2 — `Send + Sync` bounds on public types
**P1**
**Source:** `docs/improvements/rust-idioms-sentinel-send-sync.md` §Problem 2
**Challenge:** No explicit `Send + Sync` declarations on `ModalNetwork`, `KernelGraph`, etc. Library users adding async or multi-threaded code get cryptic errors.
**Direction:** Add `static_assertions::assert_impl_all!(ModalNetwork: Send, Sync)` in tests. Add `where T: Send + Sync` bounds where appropriate.

### CS-3 — Non-monotonic `current_tick` behavior
**P1**
**Source:** `docs/improvements/test-coverage-gaps.md` §4
**Challenge:** No test covers `current_tick` decreasing between calls. `saturating_sub` in extinction check silently hides this — kernels may survive or die incorrectly.
**Direction:** Add test with backward time. Document accepted behavior (likely: treat as same tick, not an error).

### CS-4 — `ModalNetwork::compact` correctness test
**P1**
**Source:** `docs/improvements/test-coverage-gaps.md` §1
**Challenge:** No test verifies cross-edge indices remain valid after compact removes extinct kernels.
**Direction:** Test: grow N kernels, extinct some, compact, verify all cross-edges reference live kernels.

### CS-5 — `SparseEdgeStore::compact` with non-empty pending
**P1**
**Source:** `docs/improvements/test-coverage-gaps.md` §2
**Challenge:** `compact()` with pending increments not yet applied — unclear if pending state is discarded or preserved.
**Direction:** Add test. Document the contract.

### CS-6 — `GestaltKernelGraph` with `DecayMode::Skip`
**P2**
**Source:** `docs/improvements/test-coverage-gaps.md` §3
**Challenge:** No integration test exercises `DecayMode::Skip` through `GestaltKernelGraph`. Edge case in emotion integration.

---

## API ergonomics

### API-1 — `ModalNetworkBuilder` deferred validation
**P1**
**Source:** `docs/improvements/modal-network-builder-deferred-validation.md`
**Challenge:** Builder validates on every `add_modality()` call — O(N²) validation cost and panics mid-build on invalid state that may be resolved by subsequent calls.
**Direction:** Move all validation to `build()`. Return `Result` from `build()`. No panics in builder methods.

### API-2 — Class alignment metadata
**P2** (deferred until mcp integration confirmed)
**Source:** `docs/improvements/2026-08-04-class-alignment.md`
**Challenge:** sokm kernels have no human-readable labels. LLM-managed class assignment needs a stable label→kernel mapping.
**Direction:** `KernelLabel` struct, stored in `KernelStore`, managed via a separate `ClassAlignmentStore`. Does not change core Hoya equation. Depends on sokm-mcp integration.

---

## Evaluation / benchmarking

### EV-1 — Cross-modal retrieval benchmark (R@K, MedR, MRR)
**P0** (gates ST-1, AF-1, AF-2)
**Source:** `docs/sota/cross-modal-evaluation.md`, `.claude/note-no-benchmark-no-large-scale.md`
**Challenge:** No benchmark measures end-to-end recall. All performance claims are theoretical. Cannot validate mmap improvement, importance-weighted extinction, or activation function selection without it.
**Direction:** Build synthetic paired dataset (modal1: text embeddings, modal2: image embeddings). Train ModalNetwork. Measure R@1, R@5, R@10, MedR, MRR for modal1→modal2 and modal2→modal1 retrieval. Script lives in `benches/` or a separate `examples/eval_cross_modal.rs`.

### EV-2 — Isolated op bench harness
**P1**
**Source:** `.claude/note-no-benchmark-no-large-scale.md` §"Plan: before any storage representation change"
**Challenge:** Profiling (2026-08-08) identified suspected hot paths but no wall-clock numbers per operation.
**Direction:** Criterion benches for: `compute_scores` (N=100, 1k, 10k, D=64/256/512), `cross_propagate_soft`, `strengthen`, `compact`. Use samply for flamegraph.

### EV-3 — Property-based tests
**P2**
**Source:** `docs/improvements/test-coverage-gaps.md` §5
**Challenge:** No property-based testing (proptest / quickcheck). Hoya equations have invariants that hold for all inputs — these should be machine-verified.
**Direction:** `proptest` crate. Properties: score ∈ [0,1], cross-edge weights bounded by `w_max`, kernel count monotonically non-decreasing until extinction fires.

---

## Architecture / Step 4+

### AR-1 — Async binding (temporal window)
**P1** (Step 4)
**Source:** `.claude/note-async-binding-agent-extension.md`, `docs/sota/binding-problem.md`
**Challenge:** Current tick model is synchronous — all modalities must activate in the same tick for binding. Agent inputs are asynchronous.
**Direction:** Two options documented in the note. Option 1 (temporal window) is lower complexity. `binding_window: u64` in config. See note for full design.

### AR-2 — Reconstruct trait method
**P3** (deferred)
**Source:** `.claude/note-reconstruct-deferred.md`
**Challenge:** No `reconstruct()` method on `Modality` trait. Would enable pattern completion (given partial input, recover full pattern). Required for Hopfield-style recall.
**Direction:** Add when a concrete use case drives it. Do not add speculatively.

### AR-3 — sokm-agent-network event-driven topology
**P3** (Step 5)
**Source:** roadmap Step 5, `docs/sota/binding-problem.md` §"mapping to sokm"
**Challenge:** ModalNetwork is synchronous and static. Agents need dynamic modality registration and asynchronous event delivery.
**Direction:** `sokm-agent-network` crate. `ActivationEvent` type. Observer pattern for cross-modal coherence detection. Temporal window W per edge.

---

## Deferred (explicit non-items)

| Item | Reason |
|------|--------|
| LLM-style quantization (int8/int4) | Wrong bottleneck — sokm bottleneck is O(N·D) Gaussian, not bandwidth; LLVM auto-vectorises |
| `reconstruct()` on `Modality` | No concrete use case yet |
| mmap during training | HashEdgeStore requires mutation — incompatible with mmap read-only |
| HRR as primary binding mechanism | Requires redesigning online Hebbian update |
| HA-GRNN multi-layer (O_ltm) | Step 6, depends on Steps 4+5 |
