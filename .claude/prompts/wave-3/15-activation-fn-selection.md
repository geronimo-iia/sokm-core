# Plan Prompt: B15 — Activation Function Selection

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Plan already written — see below.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**Status:** Plan exists at `.claude/plans/2026-08-08-activation-fn-selection.md`.
Execution prompt exists at `.claude/prompts/2026-08-08-activation-fn-selection-execution.md`.

**Prerequisite:** Wave 2 bench harness (B14) must be merged — bench coverage validates that `Compact` path performance matches expectations.

## Goal

Add `ActivationFn` enum (`Gaussian` | `Compact`) to `KernelConfig`. Wire through all scoring paths. See full plan for details.

## Action

Use existing execution prompt: `.claude/prompts/2026-08-08-activation-fn-selection-execution.md`

No new prompt needed — this entry exists to mark sequence position in Wave 3.
