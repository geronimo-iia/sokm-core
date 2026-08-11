# GestaltKernelGraph Field Encapsulation — Status

**Branch:** `refactor/gestalt-encapsulation`
**Commit:** `9838de7f94a0430e7a91f764a8f0e2faa768a673`
**Date:** 2026-08-06

## Tasks

| Task | Status | Notes |
|------|--------|-------|
| 1: Create branch | done | |
| 2: Change field visibility + add accessors + compact_with_map + test accessors | done | |
| 3: Migrate test sites in graph.rs | done | |
| 4: Migrate ConfiguredGestaltModality in modality.rs | done | |
| 5: Verify no remaining callers | done | |
| 6: Update decisions README | skipped — entry already present | `gestalt-field-encapsulation` row existed in README before execution |
| 7: Build, clippy, tests, commit | done | |

## Deviations from Plan

- **Examples not in plan:** `examples/convergence.rs` and `examples/kernel_count.rs` accessed `g.modal1.kernel_count()` / `g.modal2.kernel_count()` directly — not listed in the plan's file map. Compiler caught them in `cargo test` (examples are built as part of the workspace). Migrated to `g.kernel_count_modal1()` / `g.kernel_count_modal2()`. Both files included in the commit.

- **Task 6 already done:** The decisions README already contained the `gestalt-field-encapsulation` row. No change needed.

## Final Test Count

**429 passed, 2 ignored** across 11 suites.

## Invariants Verified

- `modal1`, `modal2`, `cross` are `pub(crate)` on `GestaltKernelGraph`
- `dim1`, `dim2` remain `pub`
- Public accessors `modal1()`, `modal2()`, `cross_edges()` added
- `compact_with_map()` added; `compact()` delegates to it
- `ConfiguredGestaltModality::compact` delegates to `graph.compact_with_map()` — duplication eliminated
- `#[cfg(test)]` accessors `set_cross_edge_for_test` and `cross_edges_mut_for_test` added
- `cargo clippy --workspace -- -D warnings` clean
