# Decision: Drop redundant compute_scores in GestaltKernelGraph::tick

**Date:** 2026-08-06
**Status:** Implemented (`83c9606`, part of kernel-tick-params refactor)

## Context

`GestaltKernelGraph::tick` called `compute_scores` twice after the two modality ticks:

```rust
let r1 = self.modal1.tick(...);
let r2 = self.modal2.tick(...);

let scores1 = compute_scores(self.modal1.kernels(), x1);  // O(N·D) — redundant
let scores2 = compute_scores(self.modal2.kernels(), x2);  // O(N·D) — redundant
```

`KernelGraph::tick` already computes Gaussian scores internally and returns them in `KernelTickReport::scores` (Invariant #7). These two calls repeated the same scan — ~768k FP operations wasted per tick at 1000 kernels × 384 dimensions.

## Decision

Use `r1.scores` and `r2.scores` directly in the filter chains. No intermediate bindings, no `.clone()`.

```rust
let mut activated1: Vec<(usize, Option<u32>)> = r1.scores
    .iter()
    .enumerate()
    .filter(|&(_, &s)| s > 0.0)
    .map(|(i, _)| (i, self.modal1.kernels().class_opt(i)))
    .collect();
if r1.grew {
    let k = self.modal1.kernel_count() - 1;
    activated1.push((k, self.modal1.kernels().class_opt(k)));
}
```

## Complication: born-on-tick kernel

`KernelTickReport::scores` is computed **pre-growth** inside `KernelGraph::tick`. A newly grown kernel is not in `r1.scores` — its score at birth is 1.0 by construction (the input vector matched no existing kernel).

The original `compute_scores` calls ran **post-tick**, so they included the new kernel. Dropping them without the `grew` guard broke `gestalt_tick_strengthens_cross_modal_edge_on_coactivation`.

Fix: when `r1.grew`, append the new kernel index explicitly to `activated1`. The new kernel's class comes from `kernels().class_opt(k)` — its label was set during growth if `class` was `Some`.

This is consistent with the birth-tick emotion lag documented in Invariant #12 — `KernelTickReport::scores` intentionally excludes the born kernel (the caller handles it). Here the caller is `GestaltKernelGraph::tick` and it now handles it correctly.

## Consequences

- Two O(N·D) Gaussian scans eliminated per `GestaltKernelGraph::tick` call
- `compute_scores` import retained in `sokm-multimodal/src/graph.rs` — still used in `recall_from` and `recall_path`
- No API change; `GestaltTickReport` structure unchanged
