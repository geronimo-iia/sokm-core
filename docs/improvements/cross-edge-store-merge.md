# Improvement: CrossEdgeStore Three-HashMap Merge

**Status:** Proposed. No plan yet. Larger refactor — serde compat must be verified.

## Problem

`CrossEdgeStore` uses three separate `HashMap`s:

```rust
pub struct CrossEdgeStore {
    weights: HashMap<(usize, usize), f64>,
    ticks:   HashMap<(usize, usize), u64>,
    reverse: HashMap<usize, Vec<usize>>,
}
```

Every edge operation touches two maps (`weights` + `ticks`) for a single logical
edge. `get`, `set`, `touch`, `last_active`, `prune_below`, `prune_inactive`, and
`reindex` all perform two separate HashMap lookups or mutations for the same key.

Merging `weights` and `ticks` into a single map eliminates one lookup per operation:

```rust
pub struct CrossEdgeStore {
    edges:   HashMap<(usize, usize), (f64, u64)>,
    reverse: HashMap<usize, Vec<usize>>,
}
```

## Goal

Merge `weights` and `ticks` into `edges: HashMap<(usize, usize), (f64, u64)>`.
All `CrossStore` trait methods updated to use the merged map. `reverse` unchanged.

## Scope

`crates/sokm-multimodal/src/cross.rs` — `CrossEdgeStore` struct and `CrossStore`
impl only. The `CrossStore` trait interface is unchanged — callers see no API
difference.

## Breaking change

The serde representation changes — any serialized `CrossEdgeStore` from before
this change is incompatible. Acceptable on the develop branch. A migration note
in `CHANGELOG.md` is required.

## Notes

`reverse` stays separate — it has a different key type (`usize` → `Vec<usize>`)
and a different access pattern (sources lookup by dst). Merging it into `edges`
would require a different data structure entirely (e.g. a bimap).

Benchmark before and after — the gain depends on HashMap overhead at the target
edge count. At low edge counts (< 1000) the difference may be negligible.
