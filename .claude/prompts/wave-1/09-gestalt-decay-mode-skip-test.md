# Plan Prompt: B9 — `GestaltKernelGraph` with `DecayMode::Skip` Test

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `test/gestalt-decay-mode-skip` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `DecayMode` enum has at least `Apply` and `Skip` variants
- `GestaltKernelGraph::tick` accepts `decay: DecayMode`
- No integration test exercises `DecayMode::Skip` through `GestaltKernelGraph`
- Test coverage gap §3 in `docs/improvements/test-coverage-gaps.md`

**Why this item exists:**
`DecayMode::Skip` on `GestaltKernelGraph` has no test — edge case in emotion integration path. Regression risk.

## Goal

Add a test in `crates/sokm-multimodal/src/graph.rs` (inline `#[cfg(test)]` block) that:
1. Trains a `GestaltKernelGraph` for N ticks with `DecayMode::Apply`
2. Records edge weights
3. Runs M more ticks with `DecayMode::Skip`
4. Asserts edge weights are unchanged (decay was skipped)

Success criteria:
- `cargo test --workspace` passes including the new test
- `cargo clippy --workspace -- -D warnings` clean

Breaking changes: none

## Plan

Plan file to write: `.claude/plans/2026-08-11-gestalt-decay-mode-skip-test.md`

**Key decisions:**
- One test, self-contained, uses `DefaultGestaltGraph`
- Assert: after `DecayMode::Skip` ticks, `cross_edge_count()` and a sampled `get_weight()` are identical to before the skip ticks
- Read `graph.rs` tests block to follow naming and fixture conventions

**Files to read before writing tasks:**
- `crates/sokm-multimodal/src/graph.rs` — existing test block at end of file
- `crates/sokm/src/lib.rs` or `crates/sokm-kernel/src/` — find `DecayMode` definition

**Do NOT change:**
- Any existing test
- Production code

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-gestalt-decay-mode-skip-test.md`

Execution prompt: `.claude/prompts/wave-1/09-gestalt-decay-mode-skip-test-execution.md`
