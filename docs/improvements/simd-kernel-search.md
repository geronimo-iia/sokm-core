# Improvement: SIMD-Accelerated Kernel Search

**Status:** Proposed. Deferred until profiling confirms novelty-check cost as a bottleneck.

## Problem

sokm's novelty check computes the full Gaussian activation for every kernel on every tick:

```
for i in 0..B:
    score_i = exp(-‖x - c_i‖² / sigma_i²)
if max(scores) < theta_k → grow new kernel
```

This is O(B × D) per tick. At B=500 kernels and D=128, that is 64k floating-point
operations per tick — fast at current scale, but it scales linearly with both kernel
count and input dimension.

The growth decision only needs `max(scores) >= theta_k` — a boolean. It does not need
all B exact scores. There is room to short-circuit.

## What already exists

`ActivationFn::Compact` (B15) eliminates the `exp()` call per kernel by switching to a
polynomial activation function. This is the correct first response to the Gaussian
bottleneck — it removes the transcendental function without approximation error or
architectural complexity. Use `Compact` before considering anything in this document.

The `simd` feature in `sokm-kernel` batches Gaussian scoring via `batch_gaussian_simd`.
Wave 3 profiling showed LLVM already auto-vectorises the scalar Gaussian loop at `-O3` —
the explicit SIMD feature regressed `gestalt_tick` by 10–23% due to codegen disruption.
The `simd` feature is not recommended for production use.

## Proposed improvements (staged)

### Stage 1 — Early-exit SIMD scan (P2)

For the novelty check, stop scanning as soon as any kernel scores >= `theta_k`. In the
common case (input close to an existing kernel), this exits after 1–5 evaluations instead
of B. No approximation error. No architectural change.

Implementation: replace the full `compute_scores_into` call in the growth check with a
dedicated `any_excited(x, theta_k)` function that returns early. The full scores are still
needed for `KernelTickReport::scores` — compute them separately only when growth does not
fire.

**Prerequisite:** profiling must confirm the novelty check is a top hot path at target B
and D. At B < 1000 and D < 256, the current scan is unlikely to be the bottleneck.

### Stage 2 — Approximate nearest-kernel filter (P3)

Use a compressed index (e.g. QJL sketch via `qjl-sketch`) to find top-k candidate kernels
by approximate inner product, then verify only those k candidates with exact Gaussian
evaluation.

**Conditions required for correctness:**
- Input vectors must be L2-normalised — inner product ranking preserves Gaussian ranking
  only when `‖x‖ = ‖c_i‖ = 1`
- Per-kernel sigma must be approximately uniform — variable sigma breaks the ranking
  preservation property
- Kernel set must be manageable to keep in sync — the compressed index must be rebuilt
  on every insertion and compaction

**Known mismatches with current sokm design:**
- sokm centroids are `f64`; QJL operates in `f32` — precision loss in the filter
- sokm kernels have per-kernel sigma — variable bandwidth not modelled by inner product
- The kernel set changes every tick (insertions) and on compact — index sync overhead

Stage 2 is only worth pursuing if Stage 1 is insufficient and the above conditions are
met in the target application.

## What QJL sketch is directly useful for

Even if sketch-based acceleration is not the right fit for the novelty check, it is
applicable to **inference-time retrieval** — finding the top-k kernels most similar to a
query after training, when the kernel set is frozen. At inference time:
- The kernel set does not change — no sync overhead
- Inputs may be normalised by the application
- Sigma variation is bounded by the trained distribution

This maps to the mmap inference path described in
`docs/improvements/mmap-memory-representation.md`. The compressed index lives alongside
the flat binary kernel store and is queried at inference time without touching the training
structures.

## When to implement

Stage 1 (early-exit): when profiling at target scale shows the novelty check scan as a
measured hot path. Re-run the Wave 3 bench baseline (`cargo bench`) at B ≥ 5000 kernels
before implementing.

Stage 2 (approximate filter): only after Stage 1 is confirmed insufficient, inputs are
verified L2-normalised in the target application, and sigma variation is bounded.

## Notes

- `ActivationFn::Compact` is the correct first response to Gaussian cost — use it before
  considering anything here.
- The early-exit optimisation interacts with `KernelTickReport::scores`: the full score
  vector is still needed by the emotion layer (`EmotionalKernelGraph`). The early-exit
  path must only skip the full scan for the growth decision, not for score reporting.
- At B < 1000 and D < 256, the O(B × D) scan is not a bottleneck at any realistic tick
  rate. Profile before implementing.
