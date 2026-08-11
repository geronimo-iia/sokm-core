# Plan Prompt: B6 — `SparseEdgeStore::get_weight` `debug_assert!`

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `fix/sparse-edge-store-invariant` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `SparseEdgeStore::get_weight` in `crates/sokm/src/sparse.rs` at line ~246
- The invariant: a weight cannot appear in both the CSR store and the pending increments simultaneously — mutual exclusion
- Violation in release mode silently returns a double-counted weight
- No assertion at the read point catches this

**Why this item exists:**
If CSR+pending mutual exclusion is ever violated, `get_weight` silently returns wrong data. A `debug_assert!` catches the violation early in test/debug builds.

## Goal

Add `debug_assert!` at the read point in `SparseEdgeStore::get_weight` verifying that an entry does not appear in both CSR and pending simultaneously. Document the invariant in a comment.

Success criteria:
- `cargo test --workspace` passes
- `cargo clippy --workspace -- -D warnings` clean
- `debug_assert!` fires if mutual exclusion is violated (test with a deliberately corrupted state if possible, or just document it)

Breaking changes: none

## Plan

Plan file to write: `.claude/plans/2026-08-11-sparse-edge-store-invariant.md`

**Key decisions:**
- `debug_assert!` only — release builds unaffected
- The exact form of the assertion depends on the data structure — read `sparse.rs` fully before writing
- If the invariant is already documented in a comment nearby, extend it rather than duplicate

**Files to read before writing tasks:**
- `crates/sokm/src/sparse.rs` — full `get_weight` implementation and struct fields
- `crates/sokm/src/store.rs` — related store traits/impls

**Do NOT change:**
- `SparseEdgeStore` public API
- Any serialization of the store

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-sparse-edge-store-invariant.md`

Execution prompt: `.claude/prompts/wave-1/06-sparse-edge-store-invariant-execution.md`
