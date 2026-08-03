# Decision: `EmotionalConfiguredModality` adapter for mutable `e_target`

**Date:** 2026-07-30
**Status:** accepted

## Context

`EmotionalKernelGraph::tick` takes `e_target: [f64; 2]` as a call-time parameter.
`EmotionalGraphConfig` already stores `emotion.optimal: EmotionState` — the same concept
under a different name. This raises the question: is `e_target` redundant, and should
`tick` read it from stored config instead?

## Why `e_target` stays as call-time state

In Hoya's HA-GRNN model, `e_target` is not fixed for the lifetime of a graph. It varies
across training phases:

- Phase 3 (self-evolution): external input is blocked; the graph trains on its own
  centroids. Hoya does not specify what `e_target` to use — it is explicitly undefined,
  meaning the caller must decide. This is a different target than normal training.
- Phase 4/5: attentive gating and intuition crystallisation may drive the system toward
  different emotional states than earlier phases.
- The multi-layer LTM structure (LTM1/LTM2/LTM3) has per-class instances — different
  class instances could plausibly be trained toward different emotional targets.

Baking `e_target` into stored config would make phase-driven variation require mutating
the config between ticks — which is worse than passing it explicitly. `EmotionalKernelGraph`
correctly keeps `e_target` as a call-time parameter.

## Decision

`EmotionalConfiguredModality<S, K, P>` is an adapter in `sokm-emotion` that wraps
`EmotionalKernelGraph` and implements `Modality`. It stores the current `e_target` as
mutable state, updated by the caller at phase transitions.

```rust
pub struct EmotionalConfiguredModality<S, K, P> {
    pub graph: EmotionalKernelGraph<S, K, P>,
    pub e_target: [f64; 2],  // updated by caller at phase transitions
}
```

`Modality::tick` reads `self.e_target` and forwards it to `graph.tick`. The base
`Modality` trait in `sokm` remains clean — no emotion-specific parameters, no sub-trait.

## What was considered

**`EmotionalModality: Modality` sub-trait** — rejected. Adding `e_target` to a sub-trait
signature would require upper layers to know about emotion concepts, or force a downcast.
Upper layers composing modalities should be emotion-agnostic.

**Fold `e_target` into `EmotionalGraphConfig::emotion.optimal`** — rejected. See above.
Phase-driven variation would require config mutation between ticks, which is more
disruptive than a dedicated mutable field on the adapter.

**Adapter outside `sokm-emotion`** — rejected. `EmotionalConfiguredModality` wraps
`EmotionalKernelGraph`, which is defined in `sokm-emotion`. The adapter belongs in
`sokm-emotion` alongside the type it wraps.

## Consequences

- `EmotionalKernelGraph::tick` signature is unchanged — `e_target` remains a parameter.
- `EmotionalKernelGraph` implements `Modality` directly for cases where `e_target` is
  fixed. `EmotionalConfiguredModality` is the entry point when `e_target` varies across
  phases.
- Upper layers composing modalities hold `Box<dyn Modality>` and never see `e_target`
  or `EmotionState`.
