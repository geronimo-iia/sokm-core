# Improvement: Extinction Min-Heap (O(K·log N))

**Status:** Proposed. Deferred until profiling confirms bottleneck at target scale.

## Problem

Kernel extinction in `KernelGraph::tick()` iterates all N kernels every tick to check
whether any have exceeded the inactivity threshold:

```
for i in 0..N:
    if current_tick - last_activated(i) > p1_kernel → mark extinct
```

This is O(N) per tick regardless of how many kernels actually go extinct. At low extinction
rates — the common case during stable training — the loop does N comparisons and marks
nothing extinct. At 10k kernels and 1kHz tick rate, this is 10M comparisons per second
spent on a check that almost never fires.

## Scope

This only applies to the **age-only extinction path** (`importance_threshold: None`).
When `importance_threshold` is set, age-only extinction in `tick()` is already disabled —
extinction moves to `compact_with_importance()` which runs between ticks, not every tick.
The min-heap optimisation is irrelevant for importance-weighted extinction.

## Goal

Replace the O(N) scan with a `BinaryHeap<Reverse<(u64, usize)>>` — a min-heap of
`(expiry_tick, kernel_idx)` pairs. On each kernel activation, push an updated entry.
On each tick, pop entries whose `expiry_tick <= current_tick` and mark them extinct.

Cost per tick: O(K·log N) where K = number of kernels going extinct that tick. When K=0
(most ticks), the heap pops nothing — near-zero cost.

## Design

**Heap entry:** `Reverse<(u64, usize)>` — min-heap by expiry tick. `Reverse` makes
`BinaryHeap` (max-heap by default) behave as a min-heap.

**Stale entry problem:** when a kernel is re-activated, its expiry tick changes. The old
entry remains in the heap. Solution: lazy deletion — when popping an entry, check whether
`last_activated(kernel_idx) + p1_kernel` still equals the popped expiry tick. If not, the
entry is stale; discard it and continue popping.

**Serialization:** the heap is transient state — it can be reconstructed from
`last_activated` values on load. Mark it `#[serde(skip)]` and rebuild lazily on the first
tick after deserialization.

**Interaction with `compact()`:** after compaction, kernel indices change. The heap must
be rebuilt from the surviving kernels' `last_activated` values. This is the same problem
as `prop_scratch` reindexing — clear and rebuild in `compact_with_map()`.

## When to implement

The practical trigger is a measured profiling result showing the O(N) extinction scan
as a top hot path at the target kernel count. The Wave 3 profiling baseline (B14) did not
show extinction in the top hot paths at N=10k — `gaussian`, `Vec::from_iter`, and
`HashMap::rehash` dominated.

Re-profile at N ≥ 50k kernels with `p1_kernel` enabled before implementing. Below that
scale the O(N) scan is not a bottleneck and the heap bookkeeping overhead (push on every
activation, rebuild on compact) may exceed the scan cost.

## Notes

- The heap only helps when K << N per tick. If extinction is aggressive (many kernels
  dying every tick), the heap overhead approaches O(N·log N) and the scan may be faster.
- This improvement is independent of `merge_similar` and `compact()` scheduling — it
  only affects the per-tick extinction check inside `tick()`.
- Importance-weighted extinction (`importance_threshold`) is the preferred path for
  production use. If that mode is adopted, this improvement becomes unnecessary.
