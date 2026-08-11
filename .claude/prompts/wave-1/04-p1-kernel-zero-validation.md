# Plan Prompt: B4 — `p1_kernel: 0` Validation

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `fix/p1-kernel-zero-validation` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `KernelConfig::p1_kernel: u64` in `crates/sokm-kernel/src/config.rs`
- `KernelConfig::validate()` exists but does NOT guard `p1_kernel == 0`
- `SokmConfig::p1` (the edge extinction param) already validates `> 0` — `KernelConfig` is inconsistent
- Setting `p1_kernel = 0` causes every kernel to go extinct within 2 ticks — a silent footgun

**Why this item exists:**
`p1_kernel = 0` is always a bug. Asymmetry with `SokmConfig::p1` validation creates inconsistent safety guarantees.

## Goal

Add `p1_kernel > 0` check to `KernelConfig::validate()`. Return a descriptive error string matching the style of existing validation errors in that function.

Success criteria:
- `cargo test --workspace` passes (add 1 test: `KernelConfig { p1_kernel: 0, ..Default::default() }.validate()` returns `Err`)
- `cargo clippy --workspace -- -D warnings` clean
- `KernelConfig::validate()` returns `Err` for `p1_kernel == 0`

Breaking changes: none (validate() already returns Result, callers that pass 0 were already broken)

## Plan

Plan file to write: `.claude/plans/2026-08-11-p1-kernel-zero-validation.md`

**Key decisions:**
- Error message: match style of existing `validate()` errors in `config.rs` — read the file before writing
- Add test in `crates/sokm-kernel/src/config.rs` (inline `#[cfg(test)]` block)
- One-task plan: add guard + add test + commit

**Files to read before writing tasks:**
- `crates/sokm-kernel/src/config.rs` — full `validate()` implementation and error message style
- `crates/sokm/src/config.rs` or equivalent — find where `SokmConfig::p1 > 0` is validated for style reference

**Do NOT change:**
- `KernelConfig` field types
- Any other validate() check

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-p1-kernel-zero-validation.md`

Execution prompt: `.claude/prompts/wave-1/04-p1-kernel-zero-validation-execution.md`
