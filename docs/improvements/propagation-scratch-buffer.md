# Improvement: Per-tick HashMap Allocation in Propagation

**Status:** Proposed. No plan yet.

## Problem

`cross_propagate_soft` and `cross_propagate_soft_reverse` allocate a new
`HashMap` on every call:

```rust
pub fn cross_propagate_soft(...) -> Vec<(usize, f64)> {
    let mut acc: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    ...
}
```

`sokm::propagate` and `sokm::propagate_soft` in `ops.rs` do the same.

On high-frequency construction paths — `ModalNetwork::tick` with N modalities
and M cross edges calls `cross_propagate_soft` M times per tick — these
allocations accumulate. At 10k kernels and 4 cross edges, each tick allocates
4 HashMaps that are immediately discarded.

`KernelGraph::tick` already solved this for intra-modal propagation with a
pre-allocated `prop_scratch: Vec<f64>` + `prop_dirty: Vec<bool>` + `prop_touched:
Vec<usize>` pattern. The same approach applies here.

## Goal

Replace per-call `HashMap` allocation in propagation functions with a caller-
supplied or internally-cached scratch buffer. Two options:

**Option A — caller-supplied scratch (zero-cost for callers that already have one):**
```rust
pub fn cross_propagate_soft_into(
    cross: &impl CrossStore,
    modal1_scores: &[(usize, f64)],
    gamma: f64,
    scratch: &mut HashMap<usize, f64>,
) -> Vec<(usize, f64)>
```

**Option B — scratch owned by `ModalNetwork` (transparent to callers):**
`ModalNetwork` holds a `Vec<HashMap<usize, f64>>` indexed by cross-edge slot,
reused across ticks.

Option B is cleaner for `ModalNetwork` callers but requires the scratch to live
on the struct. Option A is more composable for standalone use of the free functions.

## Scope

`crates/sokm-multimodal/src/cross.rs` — `cross_propagate_soft`,
`cross_propagate_soft_reverse`.

`crates/sokm/src/ops.rs` — `propagate`, `propagate_soft` (lower priority —
intra-modal propagation is already handled by the dense scratch in `KernelGraph::tick`).

## Notes

This is a performance optimization, not a correctness fix. Defer until profiling
confirms allocation is a bottleneck at the target scale. The `prop_scratch`
pattern in `KernelGraph` is the reference implementation.
