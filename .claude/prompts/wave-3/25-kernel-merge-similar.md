# Plan Prompt: B25 — `KernelGraph::merge_similar`

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `feat/kernel-merge-similar` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `theta_k` gates insertion — a new kernel is NOT grown when an existing one is close enough
- After many ticks, two kernels can drift close to each other (e.g. split from a single concept) without triggering the novelty gate (they were far at insertion time)
- No `merge_similar` method exists anywhere
- Full design: `.claude/sota/kernel-merge-and-sketch-insertion.md` §Part 1

**Why this item exists:**
Over-fragmented kernel sets degrade retrieval — two kernels representing the same concept compete and split weight. `merge_similar` is the post-hoc consolidation step, complementary to `theta_k` (insertion-time gate).

## Goal

Implement `KernelGraph::merge_similar(threshold: f64) -> usize` per the spec in `kernel-merge-and-sketch-insertion.md`.

Algorithm (from doc — follow exactly):
1. Greedy O(n²) scan over all pairs (i, j), both live, same class
2. If `dist(c_i, c_j) < threshold`: merge j into i, mark j extinct, restart from i+1
3. After all merges: call `compact_with_map()` to reindex
4. Return merge count

Merge rules (from doc):
- New centroid: weighted average by activation count — `(c_i * count_i + c_j * count_j) / (count_i + count_j)`
- New sigma: `max(sigma_i, sigma_j, dist(c_i, c_j) / 2.0)`
- New activation count: `count_i + count_j`
- New last_activated: `max(last_activated_i, last_activated_j)`
- Cross-edges of j merged into i: for each edge (j, k) and (i, k), new weight = `min(w_ij + w_ik, w_max)`. If (i, k) doesn't exist, copy (j, k) with reindexed i.

Caller contract (from doc): call `compact()` first, then `merge_similar(threshold)`. Must be called between ticks.

Success criteria:
- `cargo test --workspace` passes (3 new tests: merge fires when distance < threshold, no merge when distance ≥ threshold, cross-edges of merged kernel correctly inherited)
- `cargo clippy --workspace -- -D warnings` clean
- `merge_similar` returns 0 on a graph with no close kernel pairs
- R@K benchmark (if available from B23) unchanged after merge — or documented if it changes

Breaking changes: none (additive method)

## Plan

Plan file to write: `.claude/plans/2026-08-11-kernel-merge-similar.md`

**Key decisions (from doc — read it fully before writing tasks):**
- `threshold ≈ theta_k` is the recommended default — document in the method's doc comment
- `merge_similar` calls `compact_with_map()` internally after marking j extinct — check if `compact_with_map()` exists or must be added (it returns the old→new index mapping needed to reindex cross-edges)
- If `compact_with_map()` doesn't exist: Task 1 is to add it to `KernelGraph` (returns `Vec<Option<usize>>`)
- Greedy restart (not exhaustive) — read the doc's rationale before writing
- Edge merging must correctly handle `CrossEdgeStore`'s `reverse` map

**Files to read before writing tasks:**
- `.claude/sota/kernel-merge-and-sketch-insertion.md` §Part 1 — full spec (authoritative)
- `crates/sokm-kernel/src/graph.rs` — `KernelGraph` struct, `compact()` implementation
- `crates/sokm/src/cross.rs` — `CrossEdgeStore` structure, how edges are stored and indexed
- `crates/sokm-kernel/src/store.rs` — `KernelStore` trait — what fields are accessible per kernel

**Do NOT change:**
- `KernelGraph::tick` or `compact()` signatures
- `CrossEdgeStore` public API (edge merging is done through existing methods)
- Any emotion layer

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-kernel-merge-similar.md`

Execution prompt: `.claude/prompts/wave-3/25-kernel-merge-similar-execution.md`
