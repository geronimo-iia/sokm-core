# Plan Prompt: B17 — Per-Tick HashMap Scratch Buffer in Propagation

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `perf/propagation-scratch-buffer` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `cross_propagate_soft` in `crates/sokm/src/cross.rs` at line ~240 allocates `HashMap::new()` every call
- `propagate` in `crates/sokm/src/ops.rs` at line ~108 does the same
- Improvement doc: `docs/improvements/propagation-scratch-buffer.md` — Option A (caller-supplied) and Option B (owned by `ModalNetwork`)

**Why this item exists:**
At 1kHz tick rate: ~1k heap allocations/sec from scratch maps alone. Pre-allocated reuse eliminates this.

**Prerequisite:** B14 bench harness must confirm this is a measured bottleneck before implementing.

## Goal

Implement Option B from the improvement doc: `ModalNetwork` owns scratch `HashMap` buffers, reused across ticks. Zero API change for external callers.

Success criteria:
- `cargo test --workspace` passes
- `cargo bench` shows improvement on `cross_propagate_soft` and `propagate` benches
- `cargo clippy --workspace -- -D warnings` clean
- No heap allocation of scratch maps in the hot tick path

Breaking changes: none (internal)

## Plan

Plan file to write: `.claude/plans/2026-08-11-propagation-scratch-buffer.md`

**Key decisions:**
- Option B (doc): `ModalNetwork` holds `Vec<HashMap<usize, f64>>` indexed by cross-edge slot
- `clear()` before each use — do not `drop` and reallocate
- The scratch buffer must not be serialized — `#[serde(skip)]` or keep it outside serde-derived structs
- Free-standing `cross_propagate_soft` function signature does NOT change — only `ModalNetwork::tick` path reuses the scratch

**Files to read before writing tasks:**
- `docs/improvements/propagation-scratch-buffer.md` — Option B spec
- `crates/sokm/src/cross.rs` — `cross_propagate_soft` implementation
- `crates/sokm/src/ops.rs` — `propagate` implementation
- `crates/sokm-multimodal/src/network.rs` — `ModalNetwork` tick path and struct fields

**Do NOT change:**
- `cross_propagate_soft` free-function signature
- Any serde-derived structs without careful `#[serde(skip)]`

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-propagation-scratch-buffer.md`

Execution prompt: `.claude/prompts/wave-3/17-propagation-scratch-buffer-execution.md`
