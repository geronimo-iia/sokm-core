# Plan Prompt: B12 — `SparseEdgeStore::compact` with Non-Empty Pending Test

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `test/sparse-edge-store-compact-pending` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `SparseEdgeStore` in `crates/sokm/src/sparse.rs` has a CSR portion and a pending-increments portion
- `compact()` removes extinct entries by index
- Behavior when `compact()` is called with non-empty pending increments is undocumented and untested
- Test coverage gap §2 in `docs/improvements/test-coverage-gaps.md`

**Why this item exists:**
Contract is unclear: are pending increments applied before compact, discarded, or preserved with reindexed keys? Silent data loss possible.

## Goal

Add a test that calls `SparseEdgeStore::compact` with non-empty pending increments and asserts the documented behavior. If behavior is "apply then compact" — test that. If "discard" — document and test that. First, read the implementation to determine actual behavior.

Success criteria:
- `cargo test --workspace` passes
- A doc comment on `compact()` states the pending-state contract explicitly

Breaking changes: none (or minimal doc comment addition)

## Plan

Plan file to write: `.claude/plans/2026-08-11-sparse-edge-store-compact-pending.md`

**Key decisions:**
- Determine actual behavior by reading `sparse.rs::compact()` before deciding what the test asserts
- If the behavior is "silent data loss" — that is a correctness bug; the plan must fix it before adding the test
- If the behavior is intentional — add the doc comment and the test

**Files to read before writing tasks:**
- `crates/sokm/src/sparse.rs` — full `compact()` implementation
- `crates/sokm/src/store.rs` — `EdgeStore` trait contract

**Do NOT change:**
- Any other `SparseEdgeStore` methods

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:systematic-debugging` — if compact() has a correctness bug
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-sparse-edge-store-compact-pending.md`

Execution prompt: `.claude/prompts/wave-2/12-sparse-edge-store-compact-pending-execution.md`
