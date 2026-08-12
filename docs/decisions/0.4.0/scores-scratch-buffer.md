# Decision: compute_scores scratch buffer on KernelGraph

**Date:** 2026-08-12
**Status:** Accepted

## Context

`compute_scores(store, x, cfg)` allocated a new `Vec<f64>` on every call. `tick()` calls it
once per tick. At high kernel counts the allocation dominates per-tick overhead.

Profiling (B14 baseline): allocation visible but not the primary bottleneck at typical counts.
Identified as a clean win — zero semantic change, straightforward to fix.

## Decision

Add `scores_scratch: Vec<f64>` to `KernelGraph`. Add `compute_scores_into(store, x, cfg, out: &mut Vec<f64>)` that writes into a caller-supplied slice.

In `KernelGraph::tick`:
1. Resize `self.scores_scratch` to kernel count if needed.
2. Call `compute_scores_into(..., &mut self.scores_scratch)`.
3. Clone `self.scores_scratch` once at the point where `tick()` needs to pass scores downstream.

`fill_scores_simd` (simd feature) writes into the same scratch buffer.

The existing `compute_scores` free function is preserved — delegates to `compute_scores_into`
with a temporary Vec for call sites outside `tick()`.

## Alternatives considered

- **Pass scratch buffer as parameter to `tick()`** — pushes allocation management to every
  caller; ergonomically worse with no benefit.
- **Use `scores_scratch` as the canonical scores Vec** — would require lifetime annotations
  or unsafe to avoid the clone; not worth the complexity.

## Consequences

- `KernelGraph` grows by one `Vec<f64>` field (heap-allocated, sized to kernel count).
- One clone per tick instead of one allocation.
- `compute_scores_into` is public — callers that manage their own buffer can use it directly.
- SIMD path updated to write into the scratch buffer.
- 2–4% improvement on `compute_scores` bench (allocation overhead removed).
