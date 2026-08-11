# Plan Prompt: B7 — Sentinel Values → `Option<T>`

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `fix/sentinel-values-option` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `KernelConfig::p1_kernel: u64` — `u64::MAX` means "disabled" (never extinct)
- `KernelConfig::label_inherit_threshold: u32` — `u32::MAX` means "disabled"
- Sentinel semantics invisible in the type; silently pass through arithmetic (e.g. `saturating_sub` on `u64::MAX` gives `u64::MAX - 1`, not "disabled")
- Improvement doc: `docs/improvements/rust-idioms-sentinel-send-sync.md`

**Why this item exists:**
`Option<u64>` / `Option<u32>` express "disabled" explicitly. Compiler enforces handling of both cases. Cannot be accidentally passed through arithmetic.

## Goal

Replace `p1_kernel: u64` (sentinel `u64::MAX`) with `p1_kernel: Option<u64>` and `label_inherit_threshold: u32` (sentinel `u32::MAX`) with `label_inherit_threshold: Option<u32>`. Update all call sites to match.

Success criteria:
- `cargo test --workspace` passes
- `cargo clippy --workspace -- -D warnings` clean
- No `u64::MAX` or `u32::MAX` sentinel comparisons remain in the codebase
- `p1_kernel: None` means disabled; `p1_kernel: Some(200)` means 200 ticks
- Serde: `#[serde(default)]` on new fields so existing serialized configs without the field deserialize as `None`

Breaking changes: yes — `KernelConfig` field types change. Acceptable in 0.4.0 window.

## Plan

Plan file to write: `.claude/plans/2026-08-11-sentinel-values-option.md`

**Key decisions:**
- `Option<u64>` not a newtype — keep it simple
- Default: `None` (disabled) — matches current `u64::MAX` default behaviour
- All `if p1_kernel == u64::MAX` guards → `if p1_kernel.is_none()`
- All `p1_kernel` arithmetic → `p1_kernel.map(|v| ...)` or guarded `if let Some(p) = p1_kernel`
- Serde `#[serde(default)]` attribute on both fields

**Files to read before writing tasks:**
- `crates/sokm-kernel/src/config.rs` — full struct and validate()
- `crates/sokm-kernel/src/graph.rs` — all uses of `p1_kernel` in extinction logic
- `crates/sokm-kernel/src/growth.rs` — any use of `label_inherit_threshold`
- `grep -rn 'p1_kernel\|label_inherit_threshold' crates/` — find all call sites before writing tasks

**Do NOT change:**
- `SokmConfig::p1` (separate field, not affected)
- Any other `KernelConfig` fields

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-sentinel-values-option.md`

Execution prompt: `.claude/prompts/wave-1/07-sentinel-values-option-execution.md`
