# Plan Prompt: B13 — Property-Based Tests (`proptest`)

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `test/property-based-tests` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- No property-based tests anywhere in the workspace
- Hoya equations have invariants that must hold for all valid inputs
- Review finding: "No property-based or benchmark tests — performance regressions and subtle invariant violations would be invisible."
- Test coverage gap §5 in `docs/improvements/test-coverage-gaps.md`

**Why this item exists:**
Manual tests cover chosen examples. `proptest` finds corner cases. Key invariants:
- Activation scores ∈ [0.0, 1.0]
- Cross-edge weights bounded by `w_max`
- Kernel count monotonically non-decreasing until extinction fires
- `compact()` does not change observable recall behavior

## Goal

Add `proptest`-based tests for the three most critical invariants. One `proptest` block per invariant, in the most relevant crate's test module.

Success criteria:
- `cargo test --workspace` passes (proptest runs with default seed count)
- `cargo clippy --workspace -- -D warnings` clean
- At least 3 properties covered: score bounds, weight bounds, kernel count monotonicity

Breaking changes: none

## Plan

Plan file to write: `.claude/plans/2026-08-11-property-based-tests.md`

**Key decisions:**
- `proptest` crate as dev-dependency (check if already present with `grep 'proptest' */Cargo.toml`)
- Property 1: for any valid `KernelConfig` and input vector, all scores ∈ [0.0, 1.0]
- Property 2: after N `strengthen()` calls, all cross-edge weights ≤ `w_max`
- Property 3: after N `tick()` calls with no extinction, `kernel_count() >= initial_kernel_count`
- Strategies: `prop::array::uniform(0.0f64..1.0)` for input vectors, `prop::num::u64` for ticks
- Keep strategy generation simple — do not generate full `KernelConfig` with proptest initially

**Files to read before writing tasks:**
- `crates/sokm-kernel/src/config.rs` — `KernelConfig` defaults and `w_max`
- `crates/sokm-kernel/Cargo.toml` — existing dev-dependencies
- `crates/sokm/src/cross.rs` — `strengthen()` and `w_max` usage

**Do NOT change:**
- Production code

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-property-based-tests.md`

Execution prompt: `.claude/prompts/wave-2/13-property-based-tests-execution.md`
