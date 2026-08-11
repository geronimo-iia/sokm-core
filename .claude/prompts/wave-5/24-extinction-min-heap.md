# Plan Prompt: B24 — Extinction Min-Heap (O(K·log N))

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `perf/extinction-min-heap` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- Extinction check in `crates/sokm-kernel/src/graph.rs` at lines ~425–435: iterates all N kernels every tick
- O(N) per tick even when nothing is extinct
- Review finding: "A min-heap of `(last_activated + p1_kernel, idx)` would reduce to O(K·log N) where K = extinct per tick. Valid at scale. Defer until profiling confirms bottleneck."

**Prerequisites:**
- B14 bench harness — profiling must confirm O(N) extinction is a measured bottleneck at target N
- B19 importance-weighted extinction — extinction logic must be stable before adding a heap

**Why this item exists:**
At 10k kernels + 1kHz tick rate: 10M comparisons/sec just for extinction. Min-heap amortizes to near-zero when few kernels are extinct per tick.

## Goal

Replace the O(N) extinction scan with a `BinaryHeap<Reverse<(u64, usize)>>` (min-heap of `(expiry_tick, kernel_idx)`). On each kernel activation, update or push its entry. On each tick, pop expired entries.

Success criteria:
- `cargo test --workspace` passes (behavior identical to O(N) scan)
- `cargo bench` shows measurable improvement at N=10k kernels
- `cargo clippy --workspace -- -D warnings` clean
- Heap entries are consistent with `last_activated` — no stale entries cause false extinctions

Breaking changes: none (internal)

## Plan

Plan file to write: `.claude/plans/2026-08-11-extinction-min-heap.md`

**Key decisions:**
- Heap entry: `Reverse<(u64, usize)>` where `(expiry_tick, kernel_idx)` — min-heap by expiry
- Stale entry problem: when a kernel is re-activated, push a new entry with updated expiry. Pop and discard entries whose `kernel_idx` is not at the expected expiry (lazy deletion)
- Heap lives in `KernelGraph` struct — not serialized (reconstructed from `last_activated` on deserialization/load)
- `#[serde(skip)]` on heap field; rebuild in `post_deserialize` or lazily on first tick

**Files to read before writing tasks:**
- `crates/sokm-kernel/src/graph.rs` — full extinction logic at ~lines 425–435
- `crates/sokm-kernel/src/store.rs` — `KernelStore` trait and `last_activated` accessor

**Do NOT change:**
- `KernelGraph` public API
- Importance-weighted extinction logic from B19 (heap must work with both age-only and importance-weighted modes)

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-extinction-min-heap.md`

Execution prompt: `.claude/prompts/wave-5/24-extinction-min-heap-execution.md`
