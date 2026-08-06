# Improvement: GestaltKernelGraph Field Encapsulation

**Status:** Proposed. No plan yet.

## Problem

`GestaltKernelGraph` exposes all five fields as `pub`:

```rust
pub modal1: KernelGraph<S1, K1>,
pub modal2: KernelGraph<S2, K2>,
pub cross: CrossEdgeStore,
pub dim1: usize,
pub dim2: usize,
```

`cross: CrossEdgeStore` being `pub` allows callers to call `cross.set(i, j, w)`
directly, bypassing the `strengthen()` / `w_init` initialization contract. An edge
created via `set` starts at an arbitrary weight rather than `w_init`, and its tick
entry is never set — `prune_inactive` will prune it on the next tick.

`modal1` and `modal2` being `pub` exposes `compact()` and `set_edge()` directly.
Calling `modal1.compact()` without calling `self.cross.reindex(...)` corrupts the
cross-edge store silently — kernel indices in `cross` become stale with no error.

`sokm-multimodal` is a library crate. These fields are part of the public semver
surface. Any downstream user can write code that depends on direct field access,
making future encapsulation a breaking change.

## Goal

Replace direct field access with accessor methods that enforce invariants:

- Read-only access to `modal1`, `modal2`, `cross` via `&self` accessors
- `dim1`, `dim2` remain `pub` — they are structural, not behavioral
- Remove or gate the `pub` on `cross` — callers who need to inspect cross edges
  use `cross_edge_count()` and `recall_from()`
- Compact must go through `GestaltKernelGraph::compact()`, not `modal1.compact()`
  directly

## Scope

`crates/sokm-multimodal/src/graph.rs` only. No changes to `sokm-kernel` or `sokm`.

## Notes

The existing test suite uses `g.cross.set(...)` directly in several tests
(`gestalt_compact_drops_cross_edges_involving_extinct_kernel`,
`inactivity_pruning_fires`). These tests will need to be rewritten to use
`GestaltKernelGraph::tick` to establish cross edges, or a `#[cfg(test)]`
accessor can be added temporarily.

`dim1` and `dim2` are structural — they define the input split and have no
behavioral invariant to protect. They can stay `pub`.
