# Plan Prompt: B10 — Non-Monotonic `current_tick` Test

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `test/non-monotonic-tick` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `KernelGraph::tick` and `GestaltKernelGraph::tick` both accept `current_tick: u64`
- `saturating_sub` in the extinction check hides underflows when `current_tick` goes backward — a kernel that should be extinct may survive, or vice versa
- No test passes a `current_tick` smaller than a previous tick
- Test coverage gap §4 in `docs/improvements/test-coverage-gaps.md`

**Why this item exists:**
Document and pin the accepted behavior for non-monotonic time rather than leave it as an invisible footgun.

## Goal

Add a test that passes a `current_tick` lower than the previous tick and asserts the accepted behavior (likely: treated as same tick, extinction not triggered incorrectly). The test title must make the behavior explicit: `backward_time_does_not_extinquish_live_kernel` or similar.

Success criteria:
- `cargo test --workspace` passes including the new test
- The test's doc comment states what behavior is guaranteed for non-monotonic ticks

Breaking changes: none

## Plan

Plan file to write: `.claude/plans/2026-08-11-non-monotonic-tick-test.md`

**Key decisions:**
- Determine accepted behavior by reading the `saturating_sub` usage in extinction logic BEFORE writing the test — the test must document reality, not desired fiction
- Add test to `crates/sokm-kernel/src/graph.rs` inline test block (same location as extinction-related tests if any)
- One test, no production code changes

**Files to read before writing tasks:**
- `crates/sokm-kernel/src/graph.rs` — extinction logic using `saturating_sub` and `current_tick`
- Existing test block in same file for fixture conventions

**Do NOT change:**
- Production code
- Any existing test

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-non-monotonic-tick-test.md`

Execution prompt: `.claude/prompts/wave-1/10-non-monotonic-tick-test-execution.md`
