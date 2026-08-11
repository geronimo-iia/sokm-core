# Plan Prompt: B16 — `CrossEdgeStore::strengthen` One-Pass Optimization

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `perf/cross-edge-strengthen-one-pass` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `CrossEdgeStore::strengthen()` in `crates/sokm/src/cross.rs` makes multiple passes over cross-edge entries
- Improvement doc: `docs/improvements/cross-edge-store-strengthen-one-pass.md`

**Why this item exists:**
Single-pass accumulation eliminates redundant iteration. Narrow, well-documented scope.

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
- Read the current `strengthen()` implementation to understand the multi-pass structure before writing tasks
- The condition for applying the optimization is stated in the doc — respect it

**Files to read before writing tasks:**
- `docs/improvements/cross-edge-store-strengthen-one-pass.md` — full spec
- `crates/sokm/src/cross.rs` — current `strengthen()` implementation
- `crates/sokm/tests/integration.rs` — existing cross-edge tests

**Do NOT change:**
- `strengthen()` public signature
- Any other `CrossEdgeStore` method

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-cross-edge-strengthen-one-pass.md`

Execution prompt: `.claude/prompts/wave-3/16-cross-edge-strengthen-one-pass-execution.md`
