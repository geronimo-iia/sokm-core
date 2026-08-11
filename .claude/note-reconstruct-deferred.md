# Note: `reconstruct()` not added to `Modality` trait

**Date:** 2026-07-31

## What it would do

Given the current state of a modality and a query input `x`, produce an output vector
in the original input space. Hoya's STM blend is the concrete form:

```
o = λ·c_k + (1−λ)·x
```

The output combiner then does `o_NET = max(v_i · o_LTMi)` across layers — this is
the mechanism by which the HA-GRNN multi-layer LTM produces a single output.

## Why it was not added

**No consumer exists yet.** The output combiner and phase scheduler are not implemented.
Adding an interface before its caller exists means guessing the signature wrong and
breaking it later.

**The signature is non-trivial for GestaltKernelGraph.** `reconstruct` for a single
`KernelGraph` outputs `dim` floats. For `GestaltKernelGraph` the output dimension is
ambiguous — `dim1 + dim2`, or just one half depending on the use case. A `src`
parameter would be needed, which doesn't fit a uniform trait method cleanly.

**`score()` is sufficient for current use cases.** Sparse activations cover cross-modal
recall and the strengthening loop. The output combiner is a higher-level concern.

## When to add it

When the phase scheduler or output combiner is implemented and the call site makes the
correct signature obvious. Likely signature at that point:

```rust
fn reconstruct(&self, x: &[f64]) -> Vec<f64>;
```

For `GestaltKernelGraph` this may need to live outside the trait entirely, or require
a separate `ReconstructableModality: Modality` sub-trait scoped to single-modality
implementations only.

## Related

- `docs/decisions/0.4.0/modality-trait-in-sokm.md` — trait design and rationale
- `.claude/design/design-sokm-ha-grnn-gaps.md` — HA-GRNN output combiner context
