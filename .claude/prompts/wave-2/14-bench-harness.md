# Plan Prompt: B14 — Isolated Op Bench Harness (Criterion + Samply)

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `feat/bench-harness` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `criterion` is declared as a dev-dependency but `benches/` directories are sparse or empty in most crates
- Profiling (2026-08-08) identified hot paths but has no wall-clock numbers per operation
- Full plan in `.claude/note-no-benchmark-no-large-scale.md` §"Plan: before any storage representation change"
- Test coverage gap §6 in `docs/improvements/test-coverage-gaps.md`

**Why this item exists:**
Waves 3 and 5 (algorithm + mmap) require a baseline. Without it, no storage or algorithm change can be validated for performance. This is the gating item for those waves.

## Goal

Add `criterion` bench suites measuring these isolated operations at N=100, 1k, 10k kernels and D=64, 256, 512:
- `compute_scores` (Gaussian path)
- `cross_propagate_soft`
- `strengthen`
- `compact`

Plus one end-to-end bench: N ticks on a 2-modality `ModalNetwork`.

Success criteria:
- `cargo bench --workspace` runs without error
- Each bench produces a criterion HTML report
- Flamegraph via `samply` documented in a `PROFILING.md` or inline comment

Breaking changes: none (dev-only)

## Plan

Plan file to write: `.claude/plans/2026-08-11-bench-harness.md`

**Key decisions:**
- Follow the step-by-step plan already written in `.claude/note-no-benchmark-no-large-scale.md` — do NOT deviate
- `cargo-criterion` or plain `criterion` — use whatever is already in `Cargo.toml`
- Bench input generation: fixed-seed random vectors (not proptest strategies)
- `samply` installation documented in a `PROFILING.md` at repo root, not in the plan
- Each bench file is one crate's responsibility: `crates/sokm-kernel/benches/kernel.rs`, `crates/sokm/benches/tick.rs`, `crates/sokm-multimodal/benches/gestalt.rs`

**Files to read before writing tasks:**
- `.claude/note-no-benchmark-no-large-scale.md` — full profiling plan (authoritative)
- `crates/sokm-kernel/benches/kernel.rs` — existing bench content (may already have some)
- `crates/sokm/benches/tick.rs` — existing bench content
- `crates/sokm-multimodal/benches/gestalt.rs` — existing bench content
- `crates/sokm-kernel/Cargo.toml` — verify criterion version and features

**Do NOT change:**
- Production code
- Any existing bench (extend, don't replace)

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-bench-harness.md`

Execution prompt: `.claude/prompts/wave-2/14-bench-harness-execution.md`
