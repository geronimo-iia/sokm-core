# Plan Prompt: B3 — `ModalNetworkBuilder::build() -> Result`

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `fix/modal-network-builder-validation` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `ModalNetworkBuilder` in `crates/sokm-multimodal/src/` validates on each `add_modality()` call, potentially panicking mid-build on state that may be resolved by subsequent calls
- `build()` currently returns `ModalNetwork` (infallible)
- Improvement doc: `docs/improvements/modal-network-builder-deferred-validation.md`

**Why this item exists:**
Validation should fire at `build()`, not during construction. Early panics produce confusing errors. `build() -> Result` is idiomatic Rust for builder patterns.

## Goal

Move all validation from `add_modality()` / `connect()` to `build()`. Change `build()` signature to `build() -> Result<ModalNetwork, String>` (or a typed error enum). All existing tests must be updated to call `.build().unwrap()` or `.expect()`.

Success criteria:
- `cargo test --workspace` passes
- `cargo clippy --workspace -- -D warnings` clean
- `build()` returns `Result<ModalNetwork, ModalNetworkBuildError>` (or `String`)
- No panics in `add_modality()` or `connect()`
- Validation errors are returned, not panicked

Breaking changes: yes — `build()` return type changes. Acceptable in 0.4.0 window.

## Plan

Plan file to write: `.claude/plans/2026-08-11-modal-network-builder-validation.md`

**Key decisions (from improvement doc):**
- All validation deferred to `build()` — `add_modality()` and `connect()` are infallible
- Error type: `ModalNetworkBuildError` enum with variants for: duplicate connection, out-of-bounds modality index, empty network
- `#[must_use]` on `build()` result
- Update all callers: grep `\.build()` across workspace before writing tasks

**Files to read before writing tasks:**
- `crates/sokm-multimodal/src/` (list files first — builder may be in `builder.rs` or `network.rs`)
- Any test file that calls `ModalNetworkBuilder::build()`
- `crates/sokm-multimodal/src/network.rs` — current `ModalNetwork::new` and builder

**Do NOT change:**
- `ModalNetwork` struct fields or `tick()` signature
- `CrossEdgeStore` or modality registration logic beyond validation removal

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-modal-network-builder-validation.md`

Execution prompt: `.claude/prompts/wave-1/03-modal-network-builder-deferred-validation-execution.md`
