# sokm-core invariants

Invariants that must hold across the entire codebase. Each entry names the
invariant, states where it is enforced, and explains what breaks if it is
violated.


## 1. Same-class strengthening filter

**Location:** `sokm/src/ops.rs` — `strengthen()`

**Rule:** `strengthen` is class-agnostic. It never inspects kernel class labels.
The caller — `KernelGraph::tick` in `sokm-kernel` — is solely responsible for
pre-filtering `activated` to same-class pairs before passing them to
`strengthen`.

**Why it exists:** Hoya Eqs 4.6–4.7 specify that Hebbian strengthening applies
only between kernels of the same class. The `sokm` crate has no knowledge of
classes — enforcement lives one layer up in `sokm-kernel`.

**What breaks:** Passing cross-class pairs or unlabelled kernels (class = None)
to `strengthen` produces incorrect Hebbian strengthening with no error or
warning. The edge store silently accumulates weights between unrelated concepts.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — Step 8 of `tick()`, the `same_class_activated`
  filter. The `matches!` pattern explicitly excludes `None == None` pairs.
- `sokm/src/ops.rs` — `strengthen()` doc comment.


## 2. compact() must only be called between ticks

**Location:** `sokm-kernel/src/graph.rs` — `compact()` and `compact_with_map()`

**Rule:** `KernelGraph::compact` (and `compact_with_map`) must never be called
during a tick — not from a tick callback, not concurrently with tick.

**Why it exists:** Compaction remaps all kernel indices. Mid-tick, the following
structures hold live kernel indices that would be silently invalidated:
- `prop_scratch` / `prop_touched` — indexed by kernel position
- `stm` — holds kernel indices
- any in-flight `activated` or `fired` list

**What breaks:** Calling compact mid-tick corrupts propagation accumulation,
STM state, and the activated list for the current tick. The corruption is
silent — no panic, wrong learning.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — `compact()` and `compact_with_map()` doc
  comments.
- `sokm-kernel/src/stm.rs` — `reindex()` doc comment (called only by
  `compact_with_map`).


## 3. \[SparseEdgeStore internal\] CSR and pending are mutually exclusive per edge

**Location:** `sokm/src/sparse.rs` — `SparseEdgeStore`

**Scope:** This is an implementation invariant of `SparseEdgeStore` only. It is **not** a contract on the `EdgeStore` trait; `HashEdgeStore` and other implementations are unaffected.

**Rule:** For any canonical edge key `(a, b)` with `a <= b`, the key is present
in at most one of `csr_index` or `pending` at any time. Never both.

**Why it exists:** `get_weight` returns `csr + pending` when pending is
non-zero. If an edge were non-zero in both, `get_weight` would double-count it.

**How it is maintained:**
- `set_weight`: checks `csr_index` first; writes to CSR if found, otherwise
  writes to pending.
- `apply_increments`: same check — CSR path or pending path, never both.
- `compact()`: merges pending into CSR, then clears pending entirely.

**What breaks:** Double-counted edge weights in `get_weight`, `neighbors`, and
all propagation computations. Strengthening would overshoot `w_max`.

**Where enforced in code:**
- `sokm/src/sparse.rs` — struct-level `INVARIANT` comment.
- `sokm/src/sparse.rs` — `set_weight` and `apply_increments` implementations.


## 4. p1 boundary semantics: strict greater-than

**Location:** `sokm/src/ops.rs` — `prune()` / `prune_inactive()`

**Rule:** The inactivity pruning condition is `current_tick - last_active > p1`,
not `>= p1`. An edge touched at tick T survives for exactly p1 inactive ticks
and is pruned on tick `T + p1 + 1`.

**Why it exists:** Hoya specifies extinction *after* p1 ticks of inactivity.
Strict `>` means the edge is alive at `current_tick - T == p1` (the p1-th
inactive tick) and dead at `current_tick - T == p1 + 1`.

**What breaks:** Using `>=` would prune one tick too early, shortening edge
lifetime by one tick relative to the algorithm specification.

**Where enforced in code:**
- `sokm/src/ops.rs` — `prune()` doc comment.
- `sokm/src/sparse.rs` — `prune_inactive()` implementation.
- `sokm/src/store.rs` — `HashEdgeStore::prune_inactive()` implementation.
- Locked by test: `prune_exact_p1_boundary_not_pruned` in `sokm/src/ops.rs`.


## 5. prop_scratch is fully zeroed at the end of every tick

**Location:** `sokm-kernel/src/graph.rs` — `KernelGraph::tick()`

**Rule:** `prop_scratch` must contain only zeros when `tick()` returns. The
zero-pass at the end of tick clears only the indices recorded in `prop_touched`
(O(active × degree), not O(num_nodes)).

**Why it exists:** `prop_scratch` is reused across ticks to avoid per-tick
allocation. Any non-zero value left from tick N would be read as propagated
activation in tick N+1, causing phantom excitation.

**Corollary:** `prop_scratch.len()` is at most 1 behind `kernels.len()`. Step
1.5 resizes scratch to `kernels.len()` before propagation. On a grow tick, the
new kernel is added after Step 1.5 — scratch covers `kernels.len() - 1` for
that tick only. The new slot is initialised to 0.0 by `Vec::resize` and is
never written during that tick.

**What breaks:** Stale values in `prop_scratch` cause kernels to appear
propagation-excited on the next tick even when no firing kernel has an edge to
them. This suppresses growth incorrectly and corrupts the excited check.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — field-level `INVARIANT` comments on
  `prop_scratch`.
- `sokm-kernel/src/graph.rs` — zero-pass at end of `tick()` and at end of
  `compact_with_map()`.
- Locked by test: `prop_scratch_does_not_leak_between_ticks`.


## 6. EmotionStore length equals kernel count at all times

**Location:** `sokm-emotion/src/graph.rs` — `EmotionalKernelGraph::tick()` and
`EmotionalKernelGraph::compact()`

**Rule:** `emotions.len() == graph.kernel_count()` must hold after every `tick()`
and after every `compact()`. `emotions.push([0.0, 0.0])` is called exactly when
`report.grew` is true — one entry per kernel, no more, no less.

**Why it exists:** Per-kernel emotion variables are indexed by kernel position.
A length mismatch means `emotion_vars(i)` would access the wrong kernel's state
or panic. Salience scores computed in `tick` iterate `0..kernel_count()` —
a shorter `EmotionStore` would silently use zeroed vars for the missing kernels.

**What breaks:** Calling `emotions.push` outside of the `grew` branch, or
forgetting to call it on a grow tick, corrupts all subsequent per-kernel emotion
reads and salience computations silently.

**Where enforced in code:**
- `sokm-emotion/src/graph.rs` — struct-level doc comment on
  `EmotionalKernelGraph`.
- `sokm-emotion/src/graph.rs` — `debug_assert_eq!(emotions.len(),
  graph.kernel_count())` at the end of `tick()`.
- `sokm-emotion/src/graph.rs` — `compact()` delegates to
  `graph.compact_with_map()` and reindexes `emotions` in lockstep.
- Locked by tests: `emotion_store_grows_with_kernel`, `compact_preserves_emotion_store_len`.


## 7. KernelTickReport::scores reused for global emotion update — no second gaussian scan

**Location:** `sokm-emotion/src/graph.rs` — `EmotionalKernelGraph::tick()`

**Rule:** `EmotionalKernelGraph::tick()` must use `report.scores` (the activation
scores already computed by `KernelGraph::tick`) when calling
`update_global_emotion`. It must never recompute gaussian scores on the same
input `x` for the emotion update.

**Why it exists:** Recomputing scores would produce a second O(N·D) gaussian scan
per tick for no algorithmic gain — the scores are identical. `KernelTickReport`
exposes `scores` specifically so the emotion layer can consume them without a
redundant pass.

**What breaks:** A second gaussian scan doubles the per-tick cost for the emotion
layer. It also risks a subtle divergence if `x` or kernel centroids were mutated
between the two calls (not currently possible, but the invariant prevents the
pattern from being introduced).

**Where enforced in code:**
- `sokm-emotion/src/graph.rs` — `tick()` uses `report.scores` directly at
  Step 3 (`update_global_emotion(&report.scores, ...)`).
- `sokm-kernel/src/graph.rs` — `KernelTickReport::scores` field doc comment.


## Cross-modal invariants (sokm-multimodal)

**#8** `cross.edge_count()` equals `weights.len()` in `CrossEdgeStore` at all times.
Edges exist iff `weight > 0.0`. `set(i, j, 0.0)` removes the entry.

**#9** After `compact()`, no cross edge references an extinct kernel index.
`reindex` is called with both compact maps; edges with `None` in either map are dropped.

**#10** `touch(i, j, tick)` is a no-op when edge (i, j) has no weight entry.
Never creates a phantom tick entry for a non-existent edge.


## 11. ModalNetwork::compact(idx) must reindex all cross edges referencing idx

**Location:** `sokm-multimodal/src/network.rs` — `ModalNetwork::compact()`

**Rule:** When `compact(idx)` is called, `reindex` must be applied to every
`CrossEdgeStore` where `src == idx` OR `dst == idx`. The unchanged side must
receive an **identity map** (every index maps to itself), not an empty slice.

- `src == idx, dst != idx` → `reindex(&map, &identity[dst])`
- `src != idx, dst == idx` → `reindex(&identity[src], &map)`
- `src == idx, dst == idx` (self-loop) → `reindex(&map, &map)`

`identity[m]` is `(0..modality[m].kernel_count()).map(Some).collect()`.

**Why it exists:** `reindex` uses `map.get(old_i)` — `None` means extinct.
An empty slice returns `None` for every index, silently dropping all edges on
the unchanged side. The identity map preserves all live indices on that side.

**What breaks:** Passing `&[]` for the unchanged side drops every cross edge
involving that modality on the next compact. No panic — silent data loss.

**Where enforced in code:**
- `sokm-multimodal/src/network.rs` — `compact()` `match (src == idx, dst == idx)` arm.
- Covered by test: `compact_reindexes_cross_edges` in `network.rs`.


## 12. Birth-tick emotion lag: newly-grown kernel excluded from global emotion update

**Location:** `sokm-emotion/src/graph.rs` — `EmotionalKernelGraph::tick()`

**Rule:** On the tick when a new kernel is grown, the new kernel's activation score
(1.0 at birth — it is the exact centroid of the input) is **not** included in
`KernelTickReport::scores`. The global emotion state update (`update_global_emotion`)
uses `report.scores`, which was computed before growth. The new kernel therefore
contributes nothing to `E(n+1)` on its birth tick.

**Why it exists:** `KernelGraph::tick` computes scores at Step 1, before the growth
check at Step 4. The new kernel does not exist when scores are computed. Recomputing
scores after growth would require a second O(N·D) gaussian scan and would violate
Invariant #7 (no second gaussian scan in the emotion layer).

**Accepted by design:** The one-tick lag is a known, accepted consequence of the
score-reuse invariant (#7). On the tick after birth, the new kernel participates
normally in the global emotion update.

**What breaks if violated:** Attempting to include the new kernel's score by
recomputing after growth would introduce a second gaussian scan (violating #7)
and would require `EmotionalKernelGraph` to know about the growth event before
`KernelTickReport` is returned — a layering violation.

**Where documented:**
- `sokm-kernel/src/graph.rs` — `KernelTickReport::scores` field doc comment (Invariant #7).
- This invariant.


## 13. maintain() only valid between ticks

**Location:** `sokm-kernel/src/graph.rs` — `KernelGraph::maintain`, `KernelGraph::maintain_with_map`

**Rule:** `maintain()` must never be called during a tick — it calls `compact()` internally,
which is subject to Invariant #2. Calling `maintain()` during a tick corrupts the same
in-flight structures that `compact()` would.

**What breaks:** same as Invariant #2 — propagation scratch, STM, and activated lists hold
live kernel indices that compact would silently invalidate.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — `maintain()` doc comment.
- By composition: `maintain()` calls `compact_with_map()`, so Invariant #2 applies transitively.


## 14. Post-maintain() cross-edge indices are valid

**Location:** `sokm-multimodal/src/network.rs` — `ModalNetwork::maintain()`

**Rule:** After `ModalNetwork::maintain()` returns, all cross-edge kernel indices are valid
for the post-maintain kernel layout. `ModalNetwork::maintain()` reindexes every `CrossEdgeStore`
using the composed maps returned by each modality's `maintain()` call. Cross edges referencing
merged or extinct kernel indices are dropped automatically.

**What breaks:** Calling `recall`, `tick`, or inspecting cross edges after a per-modality
`maintain()` without calling `ModalNetwork::maintain()` would use stale kernel indices —
the same class of error as Invariants #9 and #11 for compact.

**Where enforced in code:**
- `sokm-multimodal/src/network.rs` — `maintain()` reindex pass, mirrors the compact reindex in Invariant #11.


## 15. merge_similar only merges live kernels

**Location:** `sokm-kernel/src/graph.rs` — `KernelGraph::merge_similar`

**Rule:** `merge_similar` only considers kernels that are not marked extinct. Extinct kernels
(score = 0.0 on all ticks) must be removed by a prior `compact()` call before `merge_similar`
runs. `maintain()` guarantees this ordering: it calls compact before merge_similar.

**What breaks:** Merging an extinct kernel into a live kernel would resurrect extinct state
(centroid, sigma, edges) and corrupt the resulting merged kernel.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — `maintain_with_map()` calls `compact_with_map()` before `merge_similar_with_map()`.


## 16. birth_tick is set once at growth and never mutated

**Location:** `sokm-kernel/src/unit.rs` — `KernelUnit::birth_tick`

**Rule:** `birth_tick` is set to `current_tick` when a kernel is grown and is never changed
thereafter — not during `compact`, `merge_similar`, or any other operation. The age of a
kernel at any point is `current_tick − birth_tick`.

**Why it exists:** `compact_with_importance` computes `hints[i] / age_i` to decide whether
a kernel has earned its memory slot. If `birth_tick` could be reset or overwritten, the age
calculation would be wrong and the importance ratio would be misleading.

**What breaks:** Mutating `birth_tick` after growth invalidates all subsequent
importance-weighted extinction decisions for that kernel. Age would undercount, making
recently-reset kernels appear younger and thus harder to extinct.

**Where enforced in code:**
- `sokm-kernel/src/growth.rs` — `birth_tick` set at kernel creation, field doc comment.
- `sokm-kernel/src/graph.rs` — `compact_with_map` preserves `birth_tick` via index remap; no reset.


## 17. compact_with_importance must be called between ticks

**Location:** `sokm-kernel/src/graph.rs` — `KernelGraph::compact_with_importance`

**Rule:** `compact_with_importance` internally calls `compact_with_map()` after marking
importance-deficient kernels extinct. It is subject to the same between-ticks constraint
as Invariant #2. Never call it during a tick or from a tick callback.

**What breaks:** Same as Invariant #2 — in-flight `prop_scratch`, `stm`, and `activated`
lists hold live kernel indices that compaction would silently invalidate.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — `compact_with_importance` doc comment; delegates to `compact_with_map`.


## 18. coactivation_counts deserializes to empty HashMap when missing

**Location:** `sokm-kernel/src/graph.rs` — `KernelGraph::coactivation_counts`

**Rule:** `coactivation_counts` must be decorated with `#[serde(default)]` so that
graphs serialized before this field was introduced deserialize successfully — the field
defaults to an empty `HashMap` rather than failing with a missing-field error.

**Why it exists:** `coactivation_counts` was added after `KernelGraph` was already
serializable. Without `#[serde(default)]`, loading an older snapshot would panic or
return a deserialization error.

**What breaks:** Removing `#[serde(default)]` breaks backward-compatibility for any
persisted `KernelGraph` snapshot that predates the `coactivation_counts` field.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — `#[serde(default)]` on `coactivation_counts` field.
- Locked by test: `coactivation_counts_serde_roundtrip` (R9).


## 19. σ EMA update skipped on grow ticks

**Location:** `sokm-kernel/src/graph.rs` — `KernelGraph::tick`, adaptive σ block

**Rule:** When `sigma_lr` is enabled, the EMA update `σ ← σ + α·(‖x−c‖ − σ)` must not run
on the tick that grew the new kernel (`grew == true`). On a grow tick the activated kernel is
the freshly created one, whose centroid is exactly `x`, so `‖x−c‖ = 0` and the update would
immediately collapse σ toward zero regardless of `sigma_min`.

**Why it exists:** New kernels are seeded with `sigma_0` (the calibrated initial bandwidth).
Applying EMA on the birth tick with distance 0 would shrink σ on the very first activation —
before the kernel has seen any representative variance — defeating the purpose of `sigma_0`.

**What breaks:** Removing the `!grew` guard causes newly grown kernels to have their σ
incorrectly collapsed toward `sigma_min` on the first tick, producing over-tight kernels that
fire too rarely and cause unbounded growth.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — `if !grew && let Some(alpha) = kernel_cfg.sigma_lr` guard.
- Locked by test: `sigma_not_updated_on_grow_tick`.


## 20. sigma_min floor always respected after EMA

**Location:** `sokm-kernel/src/graph.rs` — `KernelGraph::tick`, adaptive σ block

**Rule:** After each EMA step, the resulting σ must be clamped to `sigma_min` from below:
`new_sigma = (sigma + alpha * (d - sigma)).max(kernel_cfg.sigma_min)`. With `sigma_min = 0.0`
(the default) this is a no-op; with a positive floor it prevents σ from shrinking below the
configured minimum in dense clusters.

**Why it exists:** Without a floor, dense clusters can drive σ → 0, making kernels
degenerate (score = 0 for any x with ‖x−c‖ > 0) and causing spurious growth.

**What breaks:** Omitting the `.max(sigma_min)` clamp allows σ to underflow toward 0 in
high-density regions, breaking activation scoring for those kernels.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — `.max(kernel_cfg.sigma_min)` in the EMA update expression.
- Locked by test: `sigma_floor_respected`.


## 21. sigmas_cache is rebuilt lazily; in-place EMA update keeps it current

**Location:** `sokm-kernel/src/graph.rs` — `KernelGraph::tick`, SIMD path, adaptive σ block;
`KernelGraph::fill_scores_simd`

**Rule:** `sigmas_cache` is a parallel copy of kernel σ values used by the SIMD scoring
path. It is **not** kept continuously in sync with the store. Two distinct states exist:

- `cache_valid = false` (set by `compact()` or `grow()`): cache is stale. The next call
  to `fill_scores_simd()` rebuilds it from the store before use. Between `compact()` and
  the next `fill_scores_simd()`, `sigmas_cache` must not be read.
- `cache_valid = true`: cache matches the store. The in-place EMA update in `tick()` must
  write `sigmas_cache[activated_kernel] = new_sigma` immediately after updating the store,
  to keep the two in sync for the remainder of the tick.

**Why it exists:** Full cache rebuild is O(N). The in-place write after EMA is O(1).
Allowing the cache to go stale after an EMA update would cause subsequent SIMD scoring
in the same tick to use the old σ, corrupting grow/no-grow decisions.

**What breaks if violated:** Stale `sigmas_cache` after EMA causes `compute_scores`
(SIMD path) to score with the old σ for the updated kernel until the next rebuild.

**Where enforced in code:**
- `sokm-kernel/src/graph.rs` — `#[cfg(feature = "simd")] if self.cache_valid { self.sigmas_cache[activated_kernel] = new_sigma; }`.
- Locked by test: `sigma_cache_updated_inplace_after_ema` (`#[cfg(feature = "simd")]`).
