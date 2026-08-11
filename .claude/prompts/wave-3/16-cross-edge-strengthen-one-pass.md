# Plan Prompt: B16 — `CrossEdgeStore::strengthen` One-Pass Optimization

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `perf/cross-edge-strengthen-one-pass` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `CrossEdgeStore` has merged `edges: HashMap<(i,j),(f64,u64)>` — B18 (map merge) already landed
- `CrossStore::strengthen` default impl in `crates/sokm-multimodal/src/cross.rs` still makes two passes over `deltas`: `apply_increments` (one `get_mut`/`insert` per delta) then a second loop calling `touch` (another `get_mut` per delta)
- Improvement doc: `docs/improvements/cross-edge-store-strengthen-one-pass.md`

**Why this item exists:**
B18 merge eliminated the structural split. Remaining gap: two HashMap lookups per delta in `strengthen`. Override on `CrossEdgeStore` folds into one. Narrow, well-documented scope.

## Goal

Rewrite `CrossEdgeStore::strengthen()` to accumulate all updates in a single pass. Observable behavior must be identical.

Success criteria:
- `cargo test --workspace` passes (no behavior change)
- `cargo bench` shows improvement on `strengthen` bench (requires B14)
- `cargo clippy --workspace -- -D warnings` clean

Breaking changes: none (internal implementation)

## Plan

Plan file to write: `.claude/plans/2026-08-11-cross-edge-strengthen-one-pass.md`

**Key decisions:**
- Read the improvement doc FIRST — condition and notes are already specified
- Read `strengthen` default impl in `cross.rs` — confirm two-pass structure before writing tasks
- Implement as a `strengthen` override on `CrossEdgeStore` impl block (not a trait change)
- The condition for applying the optimization is stated in the doc — respect it (profile-gated)

**Files to read before writing tasks:**
- `docs/improvements/cross-edge-store-strengthen-one-pass.md` — full spec including the one-pass code shape
- `crates/sokm-multimodal/src/cross.rs` — `CrossStore` trait default + `CrossEdgeStore` impl
- `crates/sokm-multimodal/tests/` — existing cross-edge tests

**Do NOT change:**
- `strengthen()` public signature
- Any other `CrossEdgeStore` method

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-cross-edge-strengthen-one-pass.md`

Execution prompt: `.claude/prompts/wave-3/16-cross-edge-strengthen-one-pass-execution.md`
