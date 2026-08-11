# Plan Prompt: B2 — `GestaltKernelGraph` Field Encapsulation

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `fix/gestalt-field-encapsulation` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `GestaltKernelGraph` in `crates/sokm-multimodal/src/graph.rs` exposes fields (`modal1`, `modal2`, `cross`, `dim1`, `dim2`) as `pub` — callers can mutate graph internals bypassing invariants
- Public accessor methods exist for safe read access (`kernel_count_modal1()`, `cross_edge_count()`, etc.) but fields are still `pub`

**Why this item exists:**
Public fields bypass encapsulation — callers can corrupt internal state (e.g. shrink `dim1` after kernels are grown, replace `cross` with an empty store mid-training).

## Goal

Make all `GestaltKernelGraph` struct fields `pub(crate)` or private. Existing public accessors remain. Any callers (including tests) that accessed fields directly must use the accessor methods instead.

Success criteria:
- `cargo test --workspace` passes
- `cargo clippy --workspace -- -D warnings` clean
- No `pub` fields on `GestaltKernelGraph`
- All external callers use accessor methods

Breaking changes: yes — any downstream that accessed `.modal1`, `.modal2`, `.cross`, `.dim1`, `.dim2` directly must use accessors. Acceptable in 0.4.0 window.

## Plan

Plan file to write: `.claude/plans/2026-08-11-gestalt-field-encapsulation.md`

**Key decisions:**
- Fields → `pub(crate)` first; evaluate if even that is needed or if `private` suffices
- Do NOT remove or rename accessor methods — they are the public API
- If any test in `graph.rs` uses `set_cross_edge_for_test` or similar test helpers, keep them as `#[cfg(test)] pub(crate)` — do not expose test helpers publicly
- Scan all crates for direct field access with `grep 'g\.\(modal1\|modal2\|cross\|dim1\|dim2\)'` before writing tasks

**Files to read before writing tasks:**
- `crates/sokm-multimodal/src/graph.rs` — struct definition and all field usages
- `crates/sokm-multimodal/src/modality.rs` — check for direct field access
- `crates/sokm-multimodal/benches/gestalt.rs` — check bench field access

**Do NOT change:**
- `GestaltKernelGraph` public method signatures
- `DefaultGestaltGraph` type alias

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-gestalt-field-encapsulation.md`

Execution prompt: `.claude/prompts/wave-1/02-gestalt-field-encapsulation-execution.md`
