# Improvement: SparseEdgeStore get_weight Invariant Enforcement

**Status:** Proposed. No plan yet.

## Problem

`SparseEdgeStore::get_weight` returns `csr_weight + pending_weight` for a given
edge key. Invariant #3 states that CSR and pending are mutually exclusive per
edge — an edge is in at most one of the two structures at any time.

If this invariant is violated (e.g. by a bug in `set_weight` or `apply_increments`),
`get_weight` silently returns a double-counted weight. In release mode there is
no assertion — the function returns an incorrect value with no indication of the
violation.

The invariant is currently enforced only by a `debug_assert` at the struct level
and by the logic in `set_weight` and `apply_increments`. A future change to
either method could break the invariant without triggering any visible failure
in release builds.

## Goal

Add a `debug_assert!` in `get_weight` that verifies the mutual exclusion
invariant at the point of use:

```rust
pub fn get_weight(&self, a: usize, b: usize) -> f64 {
    let key = canonical(a, b);
    let in_csr = self.csr_index.contains_key(&key);
    let in_pending = self.pending.contains_key(&key);
    debug_assert!(
        !(in_csr && in_pending),
        "SparseEdgeStore invariant violated: edge {:?} present in both CSR and pending",
        key
    );
    let csr = self.csr_weight(key);
    let pending = self.pending.get(&key).copied().unwrap_or(0.0);
    csr + pending
}
```

This makes invariant violations visible in debug builds at the earliest possible
point — the read — rather than only at the write.

## Scope

`crates/sokm/src/sparse.rs` — `SparseEdgeStore::get_weight` only.

## Notes

The `debug_assert!` has zero cost in release builds. It does not change behavior —
it only makes existing invariant violations detectable earlier.

The exact field names (`csr_index`, `pending`) depend on the current
`SparseEdgeStore` implementation — read `sparse.rs` before applying.
