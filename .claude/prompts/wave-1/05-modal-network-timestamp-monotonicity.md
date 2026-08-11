# Plan Prompt: B5 — `ModalNetwork` Timestamp Monotonicity

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `fix/modal-network-timestamp-monotonicity` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `ModalNetwork` in `crates/sokm-multimodal/src/network.rs` tracks `last_event_time: Vec<u64>` per modality
- Cross edges driven by different source modalities use different clocks — `prune_inactive` can prune live edges or retain dead ones if clocks diverge
- No `debug_assert!` enforces monotonicity of `event_time` passed to `tick_modality()`
- Review finding: "Acknowledged in code comment. Needs `debug_assert!` and `last_event_time` tracking."

**Why this item exists:**
Silent clock divergence causes incorrect cross-edge pruning — edges pruned too early or retained past expiry.

## Goal

Add `debug_assert!(event_time >= self.last_event_time[idx])` at the entry of `tick_modality()` (and any other method that accepts `event_time`). Document the monotonicity invariant in a comment at the field declaration.

Success criteria:
- `cargo test --workspace` passes (add 1 test: backward time triggers `debug_assert` in debug builds — use `#[should_panic]` or document accepted behavior)
- `cargo clippy --workspace -- -D warnings` clean
- `last_event_time` updated correctly on every `tick_modality` call

Breaking changes: none (`debug_assert` only fires in debug builds)

## Plan

Plan file to write: `.claude/plans/2026-08-11-modal-network-timestamp-monotonicity.md`

**Key decisions:**
- `debug_assert!` only — not a hard `Err` (callers may use wall-clock time which can briefly go backward on NTP adjustments; assertion documents intent without breaking embedded use)
- Document accepted behavior for non-monotonic time in a comment near the assert
- Verify `last_event_time` is updated after each tick — check current code before assuming

**Files to read before writing tasks:**
- `crates/sokm-multimodal/src/network.rs` — full `tick_modality()` and `last_event_time` usage
- `crates/sokm-multimodal/src/` (list files — may have a separate tick impl file)

**Do NOT change:**
- `tick()` synchronous path
- `CrossEdgeStore` pruning logic

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-modal-network-timestamp-monotonicity.md`

Execution prompt: `.claude/prompts/wave-1/05-modal-network-timestamp-monotonicity-execution.md`
