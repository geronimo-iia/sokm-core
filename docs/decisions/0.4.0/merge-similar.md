# Decision: KernelGraph::merge_similar — greedy kernel consolidation

**Date:** 2026-08-12
**Status:** Accepted

## Context

After many ticks at σ ≥ 0.5 / low `theta_k`, kernel count grows unboundedly. Theory shows
capacity scales as O(V / σ^d) — at σ=0.5, d=128, capacity is effectively unlimited and
kernels accumulate near identical centroids (see `docs/theory.md §2`).

Redundant kernels waste memory and make `compute_scores` O(n) in kernel count per tick.
No consolidation mechanism existed.

## Decision

Add `KernelGraph::merge_similar(threshold, w_max) -> usize`:

- Greedy O(n²) scan over all live kernel pairs.
- Merge pair (i, j) if Euclidean distance between centroids < `threshold`.
- Merged centroid: edge-weight-weighted average of i and j centroids.
- Merged sigma: `max(σ_i, σ_j, dist/2)` — ensures the merged kernel covers both originals.
- Edge weights transferred from j to i, clamped to `w_max`; j marked extinct.
- Greedy restart after each merge: rescan from i=0 to catch chain merges.
- `compact_with_map()` called once after all merges — single reindex pass.

Requires `S: Reindex` (same bound as `compact_with_map`).

`merge_similar_with_map` variant exposes the internal `compact_with_map` result, required
by the maintain lifecycle (see `maintain.md`).

Four `KernelStore` setters added (`set_centroid`, `set_sigma`, `set_excitation`,
`set_last_activated`) — direct assignment, bypass high-water mark, merge/restore use only.

## Threshold selection

From `docs/theory.md §2`, the activation overlap between two kernels at distance d is:

```
overlap = exp(-d² / (2σ²))
```

For overlap fraction `f`, the distance at which kernels are considered redundant:

```
threshold = σ * sqrt(-2 * ln(f))
```

Conservative default: `threshold = theta_k` (merge only kernels whose activations fully
overlap within the growth radius).

## Alternatives considered

- **k-means consolidation** — non-greedy, globally optimal cluster centres, but requires
  a fixed k and multiple passes. Greedy is simpler and sufficient for online maintenance.
- **Merge on every tick** — too expensive; O(n²) does not belong on the hot path.
  Caller-driven scheduling is the correct approach.

## Consequences

- `merge_similar` / `merge_similar_with_map` on `KernelGraph` (public).
- `KernelStore` gains four direct-assignment setters.
- `MergeSimilarConfig` in `KernelConfig` (optional, validated).
- Does not touch `tick()` — maintenance is an explicit caller operation.
