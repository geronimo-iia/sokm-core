# Note: Cross-Modal vs Intra-Modal Strengthen Asymmetry

**Date:** 2026-08-04
**Status:** Documented. Intentional design choice. No change planned.

## The asymmetry

Intra-modal strengthen (`sokm/src/ops.rs`):
```
w += δ · score_a · score_b    [EXTENSION beyond Hoya Eq 4.7]
```

Cross-modal strengthen (`sokm-multimodal/src/cross.rs`):
```
w += δ    (fixed increment, no score product)
```

Both use the same `δ` parameter. The difference is that intra-modal edges
strengthen proportionally to the product of the two activation scores, while
cross-modal edges strengthen by a fixed amount regardless of activation strength.

## Consequence

When activation scores are < 1.0 (the common case — Gaussian activation equals
1.0 only at the exact centroid), cross-modal edges strengthen faster than
intra-modal edges for the same co-activation event.

Example: two kernels with scores 0.5 each.
- Intra-modal increment: `δ · 0.5 · 0.5 = 0.25δ`
- Cross-modal increment: `δ`

The cross-modal edge strengthens 4× faster in this case.

## Why the asymmetry is intentional

Cross-modal edges bind *concepts* across modalities — the binding signal is the
co-occurrence event itself. The strength of each individual activation is already
encoded in the intra-modal Hebbian graph within each modality:

- A weakly-activated audio kernel has weak intra-modal edges to its audio neighbors
- A weakly-activated semantic kernel has weak intra-modal edges to its semantic neighbors
- The cross-modal edge records that these two concepts co-occurred

Adding score-product weighting to cross-modal edges would double-penalize weak
activations: once in the intra-modal graph (weak kernel-to-kernel links within
the modality) and again in the cross-modal graph (weak cross-modal binding).

The cross-modal layer is a binding layer, not a similarity layer. Fixed-delta
strengthen means: "these two concepts co-occurred — record it uniformly."

## If this assumption is wrong

If empirical results show cross-modal edges form too aggressively (many spurious
bindings from weak co-activations), the fix is a one-line change in
`cross_strengthen_deltas`:

```rust
// Current:
deltas.push((i, j, cfg.delta));

// Score-product variant:
// deltas.push((i, j, cfg.delta * score_i * score_j));
// (requires passing scores into cross_strengthen_deltas)
```

This would require `cross_strengthen_deltas` to accept activation scores, not
just kernel indices and class labels. The API change is small but breaking.

## Where this is documented

- `docs/algorithm.md` — Section 11, cross-modal strengthen entry, with `[INFERRED]`
  tag and asymmetry rationale
- `crates/sokm-multimodal/src/cross.rs` — `cross_strengthen_deltas` rustdoc
  (to be added)
