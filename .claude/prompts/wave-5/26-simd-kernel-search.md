# Plan Prompt: B26 — SIMD-Accelerated Kernel Search

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `perf/simd-kernel-search` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- `compute_scores` in `crates/sokm-kernel/src/graph.rs` computes Gaussian activation for all N kernels: O(N·D) per tick
- A SIMD batch path (`compute_scores_simd`) exists but coverage is partial
- LLVM auto-vectorises the Gaussian loop at -O3 (noted in `docs/decisions/0.3.0/simd-not-recommended.md`)
- Full analysis: `.claude/sota/kernel-merge-and-sketch-insertion.md` §Part 2

**Decision from doc:**
- `qjl-sketch` rejected — L2-normalisation assumption incompatible with sokm's unnormalised Euclidean distances; no online update mechanism
- Recommended path: profile first (B14), then consider `turbovec` for explicit SIMD Euclidean batches if LLVM auto-vec is insufficient

**Prerequisites (hard gates):**
- B14 bench harness — flamegraph must confirm `compute_scores` is the bottleneck
- B15 activation fn — `Compact` variant must be stable (SIMD path branches on `ActivationFn`)
- B22 mmap — kernel store layout must be stable before adding SIMD over it

## Goal

If B14 profiling confirms `compute_scores` is a bottleneck: implement explicit SIMD Euclidean distance batches over the kernel centroid array using `turbovec` (or confirm LLVM auto-vec is sufficient and close the item).

The scope is limited to `compute_scores` inner loop — not a new ANN index, not a sketch.

Success criteria (if implemented):
- `cargo bench` shows measurable improvement on `compute_scores` at N=10k, D=512
- `cargo test --workspace` passes (behavior identical — only speed changes)
- `cargo clippy --workspace -- -D warnings` clean
- Fallback to scalar when SIMD target feature unavailable

**If LLVM auto-vec is already sufficient** (confirmed by B14 flamegraph): close B26 with a doc comment in `graph.rs` stating why no explicit SIMD is needed. No code change.

Breaking changes: none (internal)

## Plan

Plan file to write: `.claude/plans/2026-08-11-simd-kernel-search.md`

**Key decisions (from doc):**
- Read `docs/decisions/0.3.0/simd-not-recommended.md` first — prior decision may still apply
- Profile before writing any SIMD code — if auto-vec covers it, stop
- If explicit SIMD needed: `turbovec` for AVX2 f64 batches, feature-gated with `#[cfg(target_feature = "avx2")]`
- Do NOT use `qjl-sketch` for any purpose — incompatible (see §Part 2 mismatch problems)
- `compute_scores_simd` already exists — extend it, do not replace

**Files to read before writing tasks:**
- `.claude/sota/kernel-merge-and-sketch-insertion.md` §Part 2 — full analysis (authoritative)
- `docs/decisions/0.3.0/simd-not-recommended.md` — prior decision
- `crates/sokm-kernel/src/graph.rs` — `compute_scores`, `compute_scores_simd`
- B14 flamegraph output — must exist before this plan is written

**Do NOT change:**
- `compute_scores` public signature
- Activation function dispatch (B15)

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-simd-kernel-search.md`

Execution prompt: `.claude/prompts/wave-5/26-simd-kernel-search-execution.md`
