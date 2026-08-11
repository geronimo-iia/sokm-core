# Plan Prompt: B19 — Importance-Weighted Extinction (EWC-Inspired)

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `feat/importance-weighted-extinction` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- Kernel extinction in `crates/sokm-kernel/src/graph.rs` uses only age: extinct if `current_tick - last_activated > p1_kernel`
- `KernelUnit` (or `DefaultKernelStore`) tracks `last_activated: u64` per kernel
- No activation count tracked per kernel
- SOTA reference: `docs/sota/continual-learning.md` §"From EWC: importance-weighted extinction", `docs/sota/online-kernel-methods.md` §"The Forgetron and sokm's extinction rule"

**Why this item exists:**
EWC shows importance should weight recency — a kernel activated many times long ago is more important than one activated once recently. Forgetron literature gives theoretical backing. Current age-only rule is a simplification that provably degrades retrieval quality at large scales.

## Goal

Replace age-only extinction with importance-weighted extinction:
- Track `activation_count: u32` per kernel (increment each `tick()` activation)
- Importance score: `I_k = activation_count / (current_tick - birth_tick + 1)` (activations per tick since birth)
- Extinct when `I_k < importance_threshold` AND `current_tick - last_activated > min_age`
- New `KernelConfig` fields: `importance_threshold: Option<f64>` (None = disabled, use age-only), `min_age: u64`

Success criteria:
- `cargo test --workspace` passes (existing tests + 3 new: extinction fires on low-importance, spared on high-importance, `None` preserves age-only behavior)
- `cargo bench` shows no regression on `compute_scores` bench
- `cargo clippy --workspace -- -D warnings` clean
- `importance_threshold: None` (default) preserves 100% backward-compatible behavior

Breaking changes: `KernelConfig` gains two new fields with defaults. Non-breaking if `#[serde(default)]` applied.

## Plan

Plan file to write: `.claude/plans/2026-08-11-importance-weighted-extinction.md`

**Key decisions:**
- Default: `importance_threshold: None` — age-only extinction, no behavior change unless opted in
- `activation_count: u32` saturates at `u32::MAX` (not a problem in practice)
- `birth_tick` field needed per kernel — check if it already exists; if not, add alongside `activation_count`
- Formula must be read-once in the extinction check — no extra allocations
- Serde: `#[serde(default)]` on new `KernelConfig` fields

**Files to read before writing tasks:**
- `crates/sokm-kernel/src/graph.rs` — extinction logic, `KernelUnit` struct, per-tick activation tracking
- `crates/sokm-kernel/src/config.rs` — `KernelConfig` struct
- `docs/sota/continual-learning.md` §"From EWC: importance-weighted extinction" — formula
- `docs/sota/online-kernel-methods.md` §"The Forgetron" — theoretical backing

**Do NOT change:**
- `KernelGraph::tick` public signature
- STM blending logic
- Any emotion layer

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-importance-weighted-extinction.md`

Execution prompt: `.claude/prompts/wave-3/19-importance-weighted-extinction-execution.md`
