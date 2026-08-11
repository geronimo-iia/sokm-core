# Plan Prompt: B1 — Redundant `compute_scores` in `GestaltKernelGraph::tick`

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `fix/redundant-compute-scores` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `GestaltKernelGraph::tick` in `crates/sokm-multimodal/src/graph.rs` calls `compute_scores` for modal1 and modal2 at lines ~121–123 immediately after calling `tick()` on each graph — but `tick()` already computed those scores internally and returned them in `KernelTickReport::scores` (Invariant #7 in `AGENTS.md`)
- `KernelTickReport` carries `scores: Vec<f64>` — already in scope after each `tick()` call

**Why this item exists:**
Two redundant O(N·D) Gaussian scans per `GestaltKernelGraph::tick` call — highest-ROI fix in the codebase per the 2026-08-04 review.

## Goal

Remove the two redundant `compute_scores` calls in `GestaltKernelGraph::tick` by extracting `r1.scores` and `r2.scores` from the `KernelTickReport` already returned by each graph's `tick()`.

Success criteria:
- `cargo test --workspace` passes (all existing tests, no new tests needed unless behaviour changes)
- `cargo clippy --workspace -- -D warnings` clean
- `GestaltKernelGraph::tick` makes exactly 0 extra `compute_scores` calls — the `KernelTickReport` scores are used directly
- No observable behaviour change — pure performance fix

Breaking changes: none

## Plan

Plan file to write: `.claude/plans/2026-08-11-redundant-compute-scores.md`

**Key decisions:**
- Extract `r1.scores` and `r2.scores` from `KernelTickReport` — do not call `compute_scores` a second time
- If `KernelTickReport::scores` field is not `pub`, make it `pub(crate)` or `pub` — derive from live code
- Do NOT change `GestaltKernelGraph::tick`'s signature

**Files to read before writing tasks:**
- `crates/sokm-multimodal/src/graph.rs` — find the exact lines of the redundant calls
- `crates/sokm-kernel/src/graph.rs` — verify `KernelTickReport::scores` field visibility and content
- `crates/sokm-kernel/src/lib.rs` — check re-exports

**Do NOT change:**
- `KernelGraph::tick` signature
- Any SIMD path
- Any test that reads `KernelTickReport`

## Skills to Invoke

- `superpowers:writing-plans` — FIRST, before reading any file
- `superpowers:verification-before-completion` — run full test suite before declaring done

## Output

Plan file: `.claude/plans/2026-08-11-redundant-compute-scores.md`

Execution prompt: `.claude/prompts/wave-1/01-redundant-compute-scores-execution.md`
