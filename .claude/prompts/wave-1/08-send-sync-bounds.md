# Plan Prompt: B8 — `Send + Sync` Bounds on Public Types

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `fix/send-sync-bounds` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- No explicit `Send + Sync` declarations on `ModalNetwork`, `KernelGraph`, `GestaltKernelGraph`, etc.
- Library users adding async or multi-threaded code get cryptic compiler errors with no hint that the type should be `Send + Sync`
- Improvement doc: `docs/improvements/rust-idioms-sentinel-send-sync.md`

**Why this item exists:**
Explicit `static_assertions::assert_impl_all!(T: Send, Sync)` in tests catch accidental regression when a non-`Send` type is added to a public struct. Users get clear errors.

## Goal

Add `static_assertions::assert_impl_all!(T: Send, Sync)` for the key public types. If any type is not currently `Send + Sync`, investigate why and fix or document.

Success criteria:
- `cargo test --workspace` passes
- `cargo clippy --workspace -- -D warnings` clean
- `static_assertions::assert_impl_all!` covering: `ModalNetwork`, `KernelGraph<_, _, _>`, `GestaltKernelGraph<_, _, _, _>`, `CrossEdgeStore`

Breaking changes: none (assertions are compile-time tests only)

## Plan

Plan file to write: `.claude/plans/2026-08-11-send-sync-bounds.md`

**Key decisions:**
- Add `static_assertions` dev-dependency to relevant crate `Cargo.toml` files if not already present
- Assertions go in `#[cfg(test)]` modules or as top-level `const _:` items
- If a type is NOT `Send + Sync`, document why in a comment — do not force-impl without understanding the reason
- Check `Box<dyn Modality>` in `ModalNetwork` — `dyn Modality` is only `Send + Sync` if the trait bound includes `Send + Sync`

**Files to read before writing tasks:**
- `crates/sokm-multimodal/src/network.rs` — `ModalNetwork` fields including `Box<dyn Modality>`
- `crates/sokm/src/lib.rs` — `Modality` trait definition and bounds
- `crates/sokm-kernel/src/graph.rs` — `KernelGraph` struct
- `crates/sokm-multimodal/Cargo.toml` — existing dev-dependencies

**Do NOT change:**
- Any `Modality` trait method signatures
- Any struct field types

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-send-sync-bounds.md`

Execution prompt: `.claude/prompts/wave-1/08-send-sync-bounds-execution.md`
