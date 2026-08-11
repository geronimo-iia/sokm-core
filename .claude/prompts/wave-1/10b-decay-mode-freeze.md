# Plan Prompt: B10b — `DecayMode::Freeze`

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop`. Create `feat/decay-mode-freeze` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `DecayMode` in `crates/sokm/src/ops.rs` has two variants: `Apply`, `Skip`
- `#[non_exhaustive]` is already on the enum (line 8)
- `DecayMode::Skip` suppresses decay but `strengthen` and `prune` still run — no pure read-only tick mode exists
- Improvement doc: `docs/improvements/decay-mode-freeze.md` — authoritative, read it first

**Why this item exists:**
Inference needs a full tick cycle (scores, STM, `KernelTickReport`) without mutating edges. `Skip` is not safe for that: `strengthen` fires when `activated` is non-empty and the constraint is implicit. `Freeze` makes the contract explicit and enforced.

## Goal

Add `DecayMode::Freeze` variant to `sokm/src/ops.rs`. When `Freeze`, `sokm::tick` returns immediately after computing `edges_alive` — no strengthen, no decay, no prune.

Success criteria:
- `cargo test --workspace` passes (2 new tests added, all existing pass)
- `cargo clippy --workspace -- -D warnings` clean
- `DecayMode::Freeze` tick leaves all edge weights and ticks unchanged
- `SokmReport::strengthened == 0` and `pruned == 0` on Freeze tick
- `KernelGraph` doc comment at label-inheritance block updated to mention `Freeze`

Breaking changes: yes — any downstream exhaustive match on `DecayMode` must add a `Freeze` arm. Acceptable in 0.4.0 window. `#[non_exhaustive]` is already on the enum so compiler warning was already present for exhaustive matches.

## Plan

No plan file needed — scope is one file, one variant, one match arm, two tests (all specified in the improvement doc). Execute directly.

**Key decisions (from doc — follow exactly):**
- Match arm returns early: `DecayMode::Freeze => return SokmReport { edges_alive: store.edge_count(), strengthened: 0, pruned: 0 }`
- Insert the arm before the existing `DecayMode::Skip` branch or in natural order
- Two tests as specified in the doc: `tick_freeze_leaves_weights_unchanged` and `tick_freeze_report_has_zero_strengthened_and_pruned`
- Update `KernelGraph::tick` comment that says "DecayMode::Skip suppresses Hebbian edge updates" — add `Freeze` mention

**Files to read before writing:**
- `docs/improvements/decay-mode-freeze.md` — full spec with exact test code
- `crates/sokm/src/ops.rs` — `tick()` implementation and existing `DecayMode` match

**Do NOT change:**
- `DecayMode::Apply` or `DecayMode::Skip` behavior
- Any signature in `sokm-kernel`, `sokm-emotion`, or `sokm-multimodal`

## Skills to Invoke

- `superpowers:verification-before-completion`

## Output

Commit: `feat(sokm): add DecayMode::Freeze for inference-time read-only tick`
