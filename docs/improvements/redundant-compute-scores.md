# Improvement: Redundant compute_scores in GestaltKernelGraph::tick

**Status:** Proposed. No plan yet. High priority — zero API changes, measurable speedup.

## Problem

`GestaltKernelGraph::tick` calls `compute_scores` twice after the two modality ticks:

```rust
let r1 = self.modal1.tick(x1, class, current_tick, &cfg.sokm, &cfg.kernel, decay);
let r2 = self.modal2.tick(x2, class, current_tick, &cfg.sokm, &cfg.kernel, decay);

let scores1 = compute_scores(self.modal1.kernels(), x1);  // redundant
let scores2 = compute_scores(self.modal2.kernels(), x2);  // redundant
```

`KernelGraph::tick` already computes gaussian scores internally and returns them
in `KernelTickReport::scores`. The two `compute_scores` calls above repeat the
same O(N·D) gaussian scan that `tick` just performed — for no algorithmic gain.

At 1000 kernels × 384 dimensions, each scan is ~384k floating-point operations.
Two redundant scans per `GestaltKernelGraph::tick` call means every Gestalt
training step wastes ~768k operations that produce identical results.

## Goal

Replace the redundant `compute_scores` calls with direct extraction from the
tick reports:

```rust
let r1 = self.modal1.tick(...);
let r2 = self.modal2.tick(...);

let activated1 = r1.scores.iter().enumerate()
    .filter(|&(_, &s)| s > 0.0)
    .map(|(i, _)| (i, self.modal1.kernels().class_opt(i)))
    .collect();

let activated2 = r2.scores.iter().enumerate()
    .filter(|&(_, &s)| s > 0.0)
    .map(|(i, _)| (i, self.modal2.kernels().class_opt(i)))
    .collect();
```

## Scope

`crates/sokm-multimodal/src/graph.rs` — `GestaltKernelGraph::tick` only.
No API changes. No changes to `sokm-kernel`.

## Notes

`KernelTickReport::scores` is documented as carrying the gaussian scores for
exactly this reuse pattern (Invariant #7). This fix is the intended use of that
invariant at the multimodal layer.

The SIMD path in `KernelGraph::tick` (`compute_scores_simd`) is also covered —
`report.scores` is populated regardless of whether SIMD or scalar scoring ran.
