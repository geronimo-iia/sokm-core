# B6 — `SparseEdgeStore::get_weight` `debug_assert!` ✓ DONE

**Status:** Already implemented — no plan needed.

**Verified:** `crates/sokm/src/sparse.rs`
- `debug_assert!` at lines 245–248 checks CSR+pending mutual exclusion
- Invariant doc on struct at lines 12–17
- `get_weight_csr_and_pending_are_disjoint_per_key` test (line 718) verifies happy path

**Gap acknowledged:** No test that forces the assert to fire. Fields are private — corruption requires `pub(crate)` or `unsafe`, not worth the API surface. Doc note on test suffices.
