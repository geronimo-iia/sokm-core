# Plan Prompt: Step 4 — Async Binding Extension (Temporal Window W)

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `feat/async-binding-temporal-window` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `ModalNetwork::tick()` is synchronous — all modalities tick in one call, cross-strengthen fires for same-tick co-activations (W=1)
- No per-modality activation state that persists across ticks
- Design note: `.claude/note-async-binding-agent-extension.md` — full analysis of two options
- SOTA ref: `docs/sota/binding-problem.md` §"rate-coded approximation" and §"implications for roadmap"

**Prerequisites:**
- Wave 1 correctness items (B1–B10) must be merged
- Particularly: B5 (timestamp monotonicity) — async binding depends on per-modality event times

**Why this item exists:**
Streaming agents produce asynchronous inputs — image arrives before label, sensor readings stagger. Binding (cross-strengthen) must fire when two modalities have both activated within a temporal window W, not just on the exact same tick.

## Goal

Add `tick_modality(modal_idx, x, input, event_time)` to `ModalNetwork` alongside the existing `tick()`. After each `tick_modality` call, check if any connected modality has also activated within `W` ticks — if so, fire cross-strengthen.

A new `binding_window: u64` parameter in `ModalNetworkConfig` (or `CrossSokmConfig`) controls W. `W=0` (or `W=1`) preserves existing synchronous behavior.

Success criteria:
- `cargo test --workspace` passes (3 new tests: same-tick binding fires, W=3 binding fires on delayed co-activation, W=0 matches existing synchronous behavior)
- `cargo clippy --workspace -- -D warnings` clean
- Existing `tick()` call path is unchanged — `tick_modality` is additive
- `binding_window: 0` (default) is backward compatible with `tick()`

Breaking changes: none if additive. `ModalNetworkConfig` gains `binding_window: u64` with default 0.

## Plan

Plan file to write: `.claude/plans/2026-08-11-async-binding-temporal-window.md`

**Key decisions (derive from note — read it fully):**
- Option 1 from the note (temporal window) — NOT Option 2 (event-driven tick). Option 1 is lower complexity and correct for this step.
- `ModalActivationState` per modality: `{ last_x: Vec<f64>, last_event_time: u64, activated: bool }` — stored in `ModalNetwork`
- Cross-strengthen check: after `tick_modality(i, ...)`, for each connected modality j, check if `|event_time_i - last_event_time_j| <= binding_window`
- Symmetric binding: both directions checked
- `ModalActivationState` is NOT serialized (transient runtime state) — `#[serde(skip)]`
- W measured in ticks, not wall-clock time

**Files to read before writing tasks:**
- `.claude/note-async-binding-agent-extension.md` — full design (authoritative for Option 1)
- `crates/sokm-multimodal/src/network.rs` — `ModalNetwork` struct and `tick()` implementation
- `crates/sokm/src/cross.rs` — `cross_strengthen_deltas` call site in `tick()`
- `docs/sota/binding-problem.md` §"rate-coded approximation" — theory behind W

**Do NOT change:**
- `tick()` synchronous path
- `CrossEdgeStore` structure (post B16–B18)
- `KernelGraph::tick` signature

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-async-binding-temporal-window.md`

Execution prompt: `.claude/prompts/step-4/async-binding-temporal-window-execution.md`

Status doc after completion: `.claude/plans/2026-08-11-async-binding-temporal-window-status.md`
