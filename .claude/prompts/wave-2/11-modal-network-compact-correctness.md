# Plan Prompt: B11 — `ModalNetwork::compact` Correctness Test

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `test/modal-network-compact-correctness` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `ModalNetwork::compact()` removes extinct kernels and reindexes
- Cross-edge indices must remain valid after compact — pointing to live kernel indices only
- No test verifies cross-edge index validity after compact removes extinct kernels
- Test coverage gap §1 in `docs/improvements/test-coverage-gaps.md`

**Why this item exists:**
`compact()` reindexes kernels — cross-edges storing old indices become invalid. A correctness test catches this regression.

## Goal

Add a test that:
1. Builds a `ModalNetwork` with 2 modalities, trains until cross-edges exist
2. Forces some kernels to extinction (advance `current_tick` past `p1_kernel`)
3. Calls `compact()`
4. Asserts all cross-edges reference valid (in-bounds) kernel indices in both modalities

Success criteria:
- `cargo test --workspace` passes
- Test fails before the fix if cross-edge reindexing is broken (regression guard)

Breaking changes: none

## Plan

Plan file to write: `.claude/plans/2026-08-11-modal-network-compact-correctness.md`

**Key decisions:**
- Understand how `compact()` reindexes cross-edges before writing — read the implementation
- The test needs access to cross-edge internal indices; find the test accessor (`set_cross_edge_for_test` or similar) or use `recall_from` as a proxy check
- Use small D (e.g. D=2 per modality) for fast training

**Files to read before writing tasks:**
- `crates/sokm-multimodal/src/network.rs` — `compact()` implementation and any test helpers
- `crates/sokm-multimodal/src/` (list files) — may be in separate file
- `crates/sokm/src/cross.rs` or equivalent — `CrossEdgeStore` index structure

**Do NOT change:**
- Production code (unless compact is actually broken — if so, fix is a prerequisite)

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-modal-network-compact-correctness.md`

Execution prompt: `.claude/prompts/wave-2/11-modal-network-compact-correctness-execution.md`
