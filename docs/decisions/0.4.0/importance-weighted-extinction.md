# Decision: Importance-Weighted Extinction

**Date:** 2026-08-13
**Status:** Accepted

## Context

Kernel extinction currently uses age only: a kernel inactive for more than `p1_kernel` ticks
is marked extinct. This treats a hub kernel (activated many times, many strong cross-edges)
identically to an isolated kernel (activated once, no edges) if both have the same
`last_activated` tick.

The Forgetron literature (`online-kernel-methods.md` §"The Forgetron and sokm's extinction
rule") gives the theoretically correct criterion: remove the support vector with the lowest
importance, where importance is its weight in the representer theorem — for a Hebbian system,
the sum of incident edge weights. A kernel with strong cross-modal connections is structurally
more important than an isolated kernel regardless of recency.

The cross-modal retrieval benchmark confirmed this scenario is real: training on 10 classes grew ~6-7 kernels per class, with
varying structural centrality. Age-only extinction cannot distinguish hub kernels from peripheral
ones.

## Decision

Replace age-only extinction with an importance-weighted criterion when
`KernelConfig::importance_threshold` is set:

```
importance(i) = activation_count(i) * (1.0 + edge_weight_sum(i))
extinct if importance(i) / age(i) < importance_threshold
```

`importance_threshold: None` (default) preserves the existing age-only behaviour exactly.

### Why this formula

- `activation_count` — intra-modal signal: how often this kernel was the best match.
  Uses the existing `excitation` counter in `KernelStore` if it is a clean monotonic
  accumulator; otherwise a new `activation_count: u32` field is added.
- `edge_weight_sum` — structural signal: how embedded the kernel is in the associative
  network. The `(1.0 + ...)` factor ensures kernels with no edges still score by activation
  frequency alone — backward compatible with single-modality use.
- `age` — normalises for kernels born at different times. A kernel activated 10 times in
  10 ticks scores the same as one activated 100 times in 100 ticks.

## Architectural decision: crate boundary

`sokm-kernel` has no knowledge of `CrossEdgeStore`. Cross-edges live in `sokm-multimodal`.
The importance formula requires both intra-modal state (activation count, age) and cross-modal
state (edge weight sum). These cannot be co-located without introducing a dependency cycle.

**Solution: importance hint injection via `Modality` trait.**

Add to the `Modality` trait in `sokm`:

```rust
fn compact_with_importance(&mut self, hints: &[f64]) -> Vec<Option<usize>> {
    self.compact()
}
```

`hints[i]` is the cross-edge weight sum for kernel `i`, computed by `ModalNetwork::compact(idx)`
from `CrossEdgeStore` before calling the modality. `KernelGraph::compact_with_importance`
combines `hints[i]` with its own intra-modal state to compute the full importance score.

Single-modality callers (`KernelGraph::compact` directly) pass no hints — the default impl
delegates to `compact()`, which uses intra-modal state only. Behaviour is unchanged.

### Why not compute edge weight sum inside `sokm-kernel`

`sokm-kernel` would need to depend on `sokm-multimodal` to access `CrossEdgeStore`. That
inverts the dependency graph — `sokm-multimodal` depends on `sokm-kernel`, not the reverse.
The hint injection pattern keeps the dependency direction correct and the trait object-safe.

### Why not move extinction entirely to `ModalNetwork`

`ModalNetwork` would need to replicate the extinction loop, the `birth_tick` / `activation_count`
accessors, and the `mark_extinct` call — all of which are internal to `KernelGraph`. The
`Modality` trait abstraction exists precisely to avoid this coupling. Extinction remains an
internal concern of the modality; `ModalNetwork` only supplies the cross-modal signal.

## Where extinction fires

Age-only extinction fires inline during `tick()` — one O(N) pass at the end of each tick.

Importance-weighted extinction fires during `compact_with_importance()` — called between ticks,
not every tick. This is intentional:

- Edge weight sums are only available at `compact()` time (injected from `ModalNetwork`).
- Computing edge weight sums every tick would be O(N × fanout) per tick — unnecessary.
- `compact()` is already an O(N) pass; adding an O(N × fanout) importance scan is acceptable
  at compact time, not at tick time.

When `importance_threshold` is set, the inline age-only check in `tick()` is disabled.
Extinction is driven entirely by `compact_with_importance()`.

## Consequences

- `KernelStore` / `DefaultKernelStore` gain `birth_tick: u64` (set at `grow()` time).
- `KernelConfig` gains `importance_threshold: Option<f64>` with `#[serde(default)]`.
- `Modality` trait gains `compact_with_importance(&mut self, hints: &[f64])` with a default
  impl — non-breaking for existing implementors.
- `ModalNetwork::compact(idx)` computes per-kernel cross-edge weight sums and calls
  `compact_with_importance` instead of `compact`.
- `KernelGraph::compact` (direct, no hints) is unchanged.
- `importance_threshold: None` (default) — zero behaviour change for all existing users.
