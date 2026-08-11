# B1 — Redundant `compute_scores` in `GestaltKernelGraph::tick` ✓ DONE

**Status:** Already fixed — do not implement.

**Verified:** 2026-08-11. `GestaltKernelGraph::tick` in `crates/sokm-multimodal/src/graph.rs`
reads `r1.scores` / `r2.scores` directly from the `KernelTickReport` returned by each
`modal.tick()` call (lines 154–173). No extra `compute_scores` call exists in `tick`.
`compute_scores` appears only in `recall_from` and `recall_cross` — correct usage.

The fix landed before this prompt was written, likely during the `r1.scores` field
refactor. No action required.
