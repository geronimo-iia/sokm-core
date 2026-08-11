# Kernel Merging and Sketch-Accelerated Insertion

Two related improvements to sokm's kernel lifecycle: merging redundant live
kernels, and using QJL compressed representations to accelerate the novelty
check that decides whether to insert a new kernel.

---

## Part 1 — Kernel Merging (`merge_similar`)

### The gap

`compact()` removes extinct kernels. Nothing removes *live* redundant kernels.

The current steady-state B is governed by insertion rate (novelty) vs extinction
rate (inactivity). There is a third regime neither mechanism handles: two kernels
inserted at different times, both remaining active, whose centroids have drifted
close together because the input distribution shifted. They are both live, both
firing, both accumulating Hebbian edges — but they are geometrically redundant.
Extinction will not remove them (they are active). `compact()` will not remove
them (they are not extinct). The only current escape is `theta_k` being high
enough to prevent the second insertion — but `theta_k` is a global parameter,
not a local correction.

Orabona, Keshet & Caputo 2009 ("Bounded Kernel-Based Online Learning", JMLR
v10) show that merging similar support vectors via projection maintains
approximation quality with fewer vectors. This is the theoretical basis for
`merge_similar`.

### Proposed API

```rust
impl<S: EdgeStore<usize> + Reindex, K: KernelStore> KernelGraph<S, K> {
    /// Merge pairs of live kernels whose centroids are within `threshold`
    /// Euclidean distance. Returns the number of merges performed.
    ///
    /// INVARIANT: must only be called between ticks, same contract as compact().
    /// Invalidates all previously obtained kernel indices.
    pub fn merge_similar(&mut self, threshold: f64) -> usize;
}
```

Caller contract: call `compact()` first to remove extinct kernels, then
`merge_similar(threshold)`. Merging on a graph with extinct kernels is
undefined — extinct kernels score 0.0 and would be incorrectly included in
distance comparisons.

### Merge rules

**Centroid**: edge-weight-weighted average.

```
w_i = sum of incident edge weights for kernel i  (or 1.0 if isolated)
c_merged = (w_i * c_i + w_j * c_j) / (w_i + w_j)
```

This is the Orabona/Forgetron criterion adapted to sokm's Hebbian structure.
A kernel with strong connections has shaped more associations and should
dominate the merged centroid. Simple average (`w_i = w_j = 1`) is a valid
fallback when both kernels are isolated (no edges).

**Sigma**: cover the region both kernels covered.

```
sigma_merged = max(sigma_i, sigma_j, dist(c_i, c_j) / 2)
```

The `dist/2` term ensures the merged kernel's receptive field spans the gap
between the two original centroids.

**Excitation**: sum.

```
excitation_merged = excitation_i + excitation_j
```

**Last activated**: max.

```
last_activated_merged = max(last_activated_i, last_activated_j)
```

**Class**: same-class only. Merging kernels of different classes would corrupt
the class structure. `merge_similar` must only merge pairs where
`class_opt(i) == class_opt(j)` (including both `None`).

**Edges**: additive, capped at `w_max`.

For each neighbour k of either i or j:
```
w_merged_k = min(w_ik + w_jk, w_max)
```

The merged kernel represents both i and j firing together, so their combined
influence on k is additive. Capping at `w_max` preserves the existing
invariant.

### Algorithm

Greedy O(n²) scan — acceptable for typical B (< 1000 kernels):

1. For all pairs (i, j) with i < j, both live, same class:
   - if `dist(c_i, c_j) < threshold`: merge j into i, mark j extinct, break
     inner loop and restart outer loop from i+1.
2. After all merges: call `compact_with_map()` to remove the newly-extinct
   kernels and reindex.
3. Return merge count.

Greedy restart (not exhaustive) is intentional: after merging j into i, the
new centroid of i may now be within threshold of another kernel. Restarting
catches this without a separate fixpoint loop.

### Interaction with `theta_k`

`merge_similar(threshold)` and `theta_k` are complementary controls:

- `theta_k` prevents insertion of a new kernel when an existing one is close
  enough (novelty gate, applied at insertion time).
- `merge_similar(threshold)` collapses kernels that became close after
  insertion (applied periodically, between ticks).

A reasonable default: `threshold ≈ theta_k`. Merging kernels that are closer
than the insertion threshold is conservative — it only merges pairs that would
not have been inserted as separate kernels under the current `theta_k`.

### Open questions

1. **Does edge merging with `min(sum, w_max)` preserve retrieval quality?**
   Needs EV-2 (bench harness) to measure R@K before and after merge.

2. **Sigma update correctness.** `max(sigma_i, sigma_j, dist/2)` is a
   principled guess. The correct formula depends on what sigma represents
   geometrically — if sigma is the RBF bandwidth, `dist/2` ensures the merged
   kernel still activates inputs in the gap region.

3. **Frequency of invocation.** `merge_similar` is O(n²). For B ~ 500 and
   streams of T ~ 10⁶ ticks, calling it every 10 000 ticks costs ~25 000
   comparisons per call — negligible. For B ~ 5000, cost is ~250 000
   comparisons per call — still fast but worth profiling.

### Backlog reference

This is improvement **KM-1** (P2). Depends on EV-2 (bench harness) to
validate that merging reduces B without degrading R@K.

---

## Part 2 — Sketch-Accelerated Kernel Insertion

### The question

sokm's novelty check (`score < theta_k` for all kernels) currently computes
the full Gaussian activation `exp(-‖x - c_i‖² / sigma²)` for every kernel on
every tick. For B ~ 500 kernels and d ~ 128 dimensions, this is 500 × 128
floating-point operations per tick — fast, but it scales as O(B × d).

Could qjl-sketch's compressed representation accelerate this?

### What qjl-sketch provides

`QJLSketch` compresses a `f32` vector into packed sign bits via random
projection. Scoring is approximate inner product via Hamming distance on sign
bits — O(B × s/8) byte operations where s is the sketch dimension (typically
s << d in bits-per-operation terms, and SIMD-friendly).

The score approximates: `score ≈ ‖q‖ · ‖k‖ · cos(angle(q, k))`

This is **inner product**, not **Gaussian activation**. The two are related but
not equivalent:

```
Gaussian:      K(x, c) = exp(-‖x - c‖² / sigma²)
Inner product: <x, c>  = ‖x‖ · ‖c‖ · cos(θ)
```

For unit-normalised vectors: `‖x - c‖² = 2 - 2<x,c>`, so
`K(x,c) = exp(-(2 - 2<x,c>) / sigma²)`. The Gaussian is a monotone function
of the inner product when both vectors are normalised. This means:

**If sokm's input vectors are L2-normalised, the inner product ranking
preserves the Gaussian ranking.** The kernel with the highest inner product
score is also the kernel with the highest Gaussian activation.

### Proposed use: approximate nearest-kernel search

The novelty check only needs to know whether *any* kernel has activation >=
`theta_k`. It does not need the exact activation values (those are returned in
`KernelTickReport::scores` for the emotion layer, but the growth decision only
needs the max).

Two-phase approach:

**Phase 1 — sketch filter (approximate):**
Use qjl-sketch to find the top-k candidate kernels by approximate inner
product. This is O(B × s/8) with SIMD Hamming ops.

**Phase 2 — exact verification:**
Compute exact Gaussian activation only for the top-k candidates. If any
candidate has activation >= `theta_k`, no growth. Otherwise, grow.

For k = 8–16, phase 2 is 8–16 exact Gaussian evaluations instead of B. At
B = 500, this is a 30–60× reduction in exact evaluations.

### Fit assessment

| Requirement | qjl-sketch capability | Fit |
|---|---|---|
| Approximate nearest kernel | `sketch.score(token, compressed_kernels)` | ✓ direct |
| f64 centroids | qjl-sketch uses f32 | ⚠ precision loss |
| Dynamic kernel set (insertions/deletions) | `KeyStore` is append-only; no delete | ✗ mismatch |
| Per-kernel sigma (variable bandwidth) | Not modelled in QJL | ✗ mismatch |
| Gaussian activation (not inner product) | QJL scores inner product | ⚠ only valid for normalised inputs |

### The mismatch problems

**Dynamic kernel set.** `KeyStore` is append-only with compaction. sokm's
kernel set changes every tick (insertions) and periodically (compact). Keeping
a `KeyStore` in sync with `KernelStore` requires re-quantizing on every
insertion and re-building on every compact. This is feasible but adds
complexity.

**Variable sigma.** sokm kernels have per-kernel sigma (set at insertion,
potentially updated). QJL's inner product approximation assumes a fixed
implicit bandwidth. If sigma varies across kernels, the inner product ranking
no longer preserves the Gaussian ranking even for normalised inputs.

**f32 vs f64.** sokm centroids are f64. QJL operates in f32. The precision
loss is likely acceptable for a filter (false negatives — missing the true
nearest kernel — are the risk), but needs validation.

### Simpler alternative: turbovec / SIMD Euclidean distance

The existing `simd` feature in sokm-kernel already batches Gaussian scoring
via `batch_gaussian_simd`. The bottleneck is the Euclidean distance
computation, not the exp(). For the novelty check specifically, we only need
`argmax(scores)` and whether `max_score >= theta_k` — we do not need all B
scores.

An early-exit SIMD scan (stop as soon as any score >= `theta_k`) would reduce
average-case cost without the complexity of maintaining a compressed index.
This is likely the right first step before introducing QJL.

### Recommended path

1. **Now (P2):** Implement `merge_similar` (Part 1). Reduces B, which reduces
   the cost of the existing O(B × d) scan.

2. **After EV-2 (P2):** Measure actual novelty-check cost as a fraction of
   tick time. If it is not the bottleneck, stop here.

3. **If bottleneck confirmed (P3):** Add early-exit SIMD scan for the novelty
   check. This is a pure optimisation with no approximation error.

4. **If early-exit is insufficient and inputs are normalised (P3):** Evaluate
   QJL-sketch as a filter. Requires: (a) confirming inputs are L2-normalised
   in the target application, (b) handling the dynamic kernel set sync, (c)
   validating that variable sigma does not break the ranking preservation
   property in practice.

### What qjl-sketch *is* directly useful for

Even if QJL is not the right fit for the novelty check, it is directly
applicable to **retrieval** — finding the top-k kernels most similar to a
query after training, for inference-time nearest-kernel lookup. This is the
mmap inference path described in `docs/improvements/mmap-memory-representation.md`:
at inference time, the kernel set is frozen, inputs may be normalised, and
sigma variation is bounded. All three mismatch problems are reduced or
eliminated in that context.

### Backlog reference

Sketch-accelerated novelty check: **KM-2** (P3, depends on EV-2 confirming
bottleneck).
QJL-accelerated inference retrieval: **KM-3** (P3, depends on mmap inference
path ST-1).

---

## Summary

| ID | Description | Priority | Depends on |
|---|---|---|---|
| KM-1 | `merge_similar(threshold)` — merge live redundant kernels | P2 | EV-2 (validation) |
| KM-2 | Early-exit SIMD novelty check | P2 | EV-2 (confirm bottleneck) |
| KM-3 | QJL-sketch filter for novelty check | P3 | KM-2, normalised inputs confirmed |
| KM-4 | QJL-sketch for inference-time retrieval | P3 | ST-1 (mmap inference path) |
