# Plan Prompt: B22 — mmap Inference Representation

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `feat/mmap-inference` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- All stores are heap-backed: `Vec<f64>` for kernels, `HashMap` for edges
- No serialization to a flat binary format suitable for mmap
- Improvement doc: `docs/improvements/mmap-memory-representation.md` — complete two-phase design, file format spec, Rust ecosystem notes

**Prerequisites (all must be merged before starting):**
- B14 bench harness — baseline measurements
- B15 activation fn — API settled
- B16–B18 algorithm improvements — `CrossEdgeStore` structure stable
- B19 importance-weighted extinction — `KernelUnit` struct stable

**Why this item exists:**
At 10k+ kernels × 512D, heap stores cost 40+ MB. mmap: zero-copy, OS-managed page eviction, cross-process sharing. Inference phase needs no heap allocation for stored state.

## Goal

Implement the two-phase design from the improvement doc:
- Training: unchanged (heap-backed stores)
- New: `write_flat(path)` — calls `compact()` then serializes to flat binary `model.sokm`
- New: `MmapKernelStore`, `CsrEdgeStore`, `MmapCrossStore` — mmap-backed `KernelStore`/`EdgeStore` trait impls
- Inference: load via `ModalNetwork::load_flat(path)` using mmap stores

Success criteria:
- `cargo test --workspace` passes (2 new tests: write_flat → load_flat round-trip, mmap recall matches heap recall)
- `cargo bench` shows mmap load time < heap load time at N=10k kernels
- `f32` used for edge weights in flat format (halves storage vs f64)
- `cargo clippy --workspace -- -D warnings` clean

Breaking changes: none (new API surface, training path unchanged)

## Plan

Plan file to write: `.claude/plans/2026-08-11-mmap-inference.md`

**Key decisions (from improvement doc — read it FULLY before writing tasks):**
- File format: header (magic, version, dim counts) + kernel centroids (f32) + CSR edge arrays (f32 weights, u32 indices) + cross-edge arrays
- `MmapKernelStore` is read-only — does NOT implement `insert` or `remove`; only `KernelStoreRead` trait
- `memmap2` crate for mmap (check if already in workspace deps)
- NUMA note (from doc): pin loading thread to correct NUMA node before first access — document, not enforce
- Version field in header — breaking changes bump version, old readers reject unknown versions

**Files to read before writing tasks:**
- `docs/improvements/mmap-memory-representation.md` — complete spec (authoritative)
- `crates/sokm-kernel/src/store.rs` or equivalent — `KernelStore` trait
- `crates/sokm/src/store.rs` — `EdgeStore` trait
- `crates/sokm/src/cross.rs` — `CrossEdgeStore` (post B16–B18 merges)
- Workspace `Cargo.toml` — existing deps

**Do NOT change:**
- Training-time store implementations
- `tick()` or `score()` logic
- Any existing serialization format (serde msgpack)

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-mmap-inference.md`

Execution prompt: `.claude/prompts/wave-5/22-mmap-inference-execution.md`
