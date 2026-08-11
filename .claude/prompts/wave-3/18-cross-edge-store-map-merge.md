# Plan Prompt: B18 — `CrossEdgeStore` Weight+Tick Map Merge

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `perf/cross-edge-store-map-merge` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `CrossEdgeStore` in `crates/sokm/src/cross.rs` maintains three `HashMap`s: `weights`, `ticks`, `reverse`
- Every lookup touches at least two maps — `weights` and `ticks` are always co-read/co-written
- Review finding: "Merging `weights` and `ticks` into `HashMap<(usize, usize), (f64, u64)>` would halve per-operation overhead. Serde compat must be verified."

**Why this item exists:**
Two HashMap operations → one per strengthen/prune/decay cycle. Measurable at high cross-edge counts.

**Prerequisite:** B14 bench harness confirms this is a bottleneck, AND B16 (one-pass strengthen) is merged first to avoid conflicting changes to the same type.

## Goal

Merge `weights: HashMap<(usize, usize), f64>` and `ticks: HashMap<(usize, usize), u64>` into a single `entries: HashMap<(usize, usize), (f64, u64)>`. Keep `reverse: HashMap<usize, Vec<usize>>` unchanged.

Success criteria:
- `cargo test --workspace` passes
- `cargo bench` shows improvement on `strengthen` and `cross_propagate_soft` benches
- `cargo clippy --workspace -- -D warnings` clean
- Serde: existing serialized `CrossEdgeStore` files are either migrated or a clear migration note is added

Breaking changes: internal — `CrossEdgeStore` serialized format changes. Document migration path.

## Plan

Plan file to write: `.claude/plans/2026-08-11-cross-edge-store-map-merge.md`

**Key decisions:**
- New field name: `entries: HashMap<(usize, usize), CrossEdgeEntry>` where `CrossEdgeEntry = (f64, u64)` — or a named struct with `weight` and `last_tick` fields (named struct preferred for readability)
- Serde: add `#[serde(rename = "entries")]` and a migration note; old format is incompatible — version bump in file format if serialization is used in sokm-rs
- `reverse` map stays separate — it indexes by single `usize` key, not a pair

**Files to read before writing tasks:**
- `crates/sokm/src/cross.rs` — full `CrossEdgeStore` struct and all methods
- `crates/sokm/src/lib.rs` — re-exports and serde feature gate
- `crates/sokm-multimodal/src/network.rs` — callers of `CrossEdgeStore` methods

**Do NOT change:**
- `CrossEdgeStore` public method signatures (return types and params stay the same)
- `reverse` map structure

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-cross-edge-store-map-merge.md`

Execution prompt: `.claude/prompts/wave-3/18-cross-edge-store-map-merge-execution.md`
