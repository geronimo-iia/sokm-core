# Decision: ActivationFn enum in KernelConfig

**Date:** 2026-08-11
**Status:** Accepted

## Context

`compute_scores` called `(-dist² / (2σ²)).exp()` unconditionally — Gaussian activation
(Hoya Eq 3.2). On the hot path, `exp()` accounts for ~55% of sample time in profiling
(8 samply profiles, `sokm_kernel::activation::gaussian` dominating `compute_scores`).

A compact activation function (Hoya Eq 3.9) has the same support shape but avoids `exp()`:

```
φ_compact(d, σ) = max(0, 1 - d² / (2σ²))
```

Zero outside `sqrt(2) * σ`, same monotonicity, no transcendental function.

## Decision

Add `ActivationFn` enum to `KernelConfig`:

```rust
pub enum ActivationFn { Gaussian, Compact }
```

`Gaussian` is the default (preserves existing behaviour). `Compact` enables the no-`exp()`
path at the cost of a slightly different activation profile.

The variant is matched inside `compute_scores` / `compute_scores_into`. No changes to
`KernelGraph::tick` or any public API beyond `KernelConfig`.

## Alternatives considered

- **SIMD `exp` approximation** — hardware-specific, feature-gated, higher complexity. Compact
  activation is simpler and avoids the problem entirely for use cases that don't need the
  exact Gaussian shape.
- **Lookup table** — accuracy/size tradeoff difficult to tune; Compact is exact.

## Consequences

- `KernelConfig` gains `activation_fn: ActivationFn` with `Default = Gaussian`.
- Existing serialized configs deserialize correctly (`#[serde(default)]`).
- Benchmark: Compact removes the `exp()` bottleneck; suitable for inference paths where
  exact Gaussian fidelity is not required.
