# Plan Prompt: B20 — `KernelGraph::tick` Parameter Grouping

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `refactor/kernel-graph-tick-params` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `KernelGraph::tick` signature: `tick(x, class, current_tick, sokm_cfg, kernel_cfg, decay)` — 6 non-`self` parameters
- Review finding: "A `tick_with` additive variant is the right fix — not a `TickContext` replacement that breaks all call sites."

**Why this item exists:**
6-param functions are hard to read and easy to call with swapped arguments (especially `sokm_cfg` vs `kernel_cfg`). An additive `tick_with` variant improves ergonomics without breaking existing callers.

## Goal

Add a `KernelGraphTickParams` struct grouping the config params, and a `tick_with(x, params: &KernelGraphTickParams)` method. The existing `tick(x, class, current_tick, sokm_cfg, kernel_cfg, decay)` stays unchanged for backward compat.

Success criteria:
- `cargo test --workspace` passes
- `cargo clippy --workspace -- -D warnings` clean
- `tick_with` is usable and documented
- Existing `tick` callers are NOT changed (additive, not replacement)

Breaking changes: none (additive)

## Plan

Plan file to write: `.claude/plans/2026-08-11-kernel-graph-tick-params.md`

**Key decisions:**
- `KernelGraphTickParams { class: Option<u32>, current_tick: u64, sokm_cfg: &SokmConfig, kernel_cfg: &KernelConfig, decay: DecayMode }` — builder or plain struct, caller decides
- `tick_with` delegates to `tick` internally — no duplication of logic
- Add `#[derive(Clone, Copy)]` to `KernelGraphTickParams` if all fields are `Copy`/`Clone`
- Location: `config.rs` or a new `tick_params.rs` in `sokm-kernel` — choose based on what makes sense for the crate's module structure

**Files to read before writing tasks:**
- `crates/sokm-kernel/src/graph.rs` — `tick()` signature and implementation
- `crates/sokm-kernel/src/config.rs` — existing config types for `#[derive]` patterns

**Do NOT change:**
- `tick()` signature
- Any caller of `tick()`

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-kernel-graph-tick-params.md`

Execution prompt: `.claude/prompts/wave-4/20-kernel-graph-tick-params-execution.md`
