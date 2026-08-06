# Improvement: Test Coverage Gaps

**Status:** Proposed. No plan yet.

## Gaps identified

### 1. `ModalNetwork::compact` correctness

The existing test `compact_reindexes_cross_edges` only checks that edge count
does not increase after compact:

```rust
assert!(after <= before);
```

It does not verify that a specific cross edge connecting two surviving kernels
actually survives compact with the correct reindexed key. A bug in `reindex`
that drops all edges would pass this test.

**Needed:** A test that trains two modalities, verifies a specific cross edge
exists (by checking `recall` returns results), calls `compact` on both, then
verifies `recall` still returns results. This proves surviving edges are
reindexed correctly, not just that the count is non-negative.

### 2. `SparseEdgeStore::compact` with pending-not-empty

No test covers the path where `compact()` is called on a `SparseEdgeStore` that
has entries in the pending buffer (i.e. edges added since the last CSR flush).
The pending buffer must be merged into CSR before compaction — if this path is
broken, edges added recently would be silently dropped.

### 3. `GestaltKernelGraph` with `DecayMode::Skip`

No test exercises `GestaltKernelGraph::tick` with `DecayMode::Skip`. The skip
path is tested in `KernelGraph` and `sokm::tick` but not at the Gestalt level.
A regression in how `DecayMode` is threaded through `GestaltKernelGraph::tick`
would be invisible.

### 4. Non-monotonic `current_tick`

No test passes a `current_tick` smaller than the previous tick. `saturating_sub`
in the extinction check hides underflows silently — a kernel that should be
extinct might survive, or vice versa. A test with backward time would document
the accepted behavior.

### 5. Property-based tests

No `proptest` or `quickcheck` in the workspace. Properties that should hold
regardless of input:

- Decay strictly reduces all edge weights (for any `xi > 0`)
- `prune` never removes an edge strengthened on the same tick
- `compact()` preserves all live kernel centroids exactly
- `recall` returns empty when no cross edges exist (regardless of input)

These are currently only tested at specific values. Fuzz testing would catch
edge cases in floating-point comparisons and boundary conditions.

### 6. Benchmark harness

The `criterion` dependency is declared but no `benches/` directory exists in
any crate. Performance regressions in the O(N·D) gaussian scan, the
`cross_propagate_soft` HashMap allocation, or the `SparseEdgeStore` CSR path
would be invisible until they cause visible failures in production.

**Needed:** At minimum, a benchmark for `KernelGraph::tick` at 1000 kernels ×
384 dimensions, and `GestaltKernelGraph::tick` at the same scale.

## Scope

Gaps 1–4: `crates/sokm-multimodal/src/network.rs`, `crates/sokm/src/sparse.rs`,
`crates/sokm-multimodal/src/graph.rs`, `crates/sokm-kernel/src/graph.rs`.

Gap 5: requires adding `proptest` to `[dev-dependencies]` in affected crates.

Gap 6: requires creating `benches/` directories and adding `criterion` as a
proper bench dependency.
