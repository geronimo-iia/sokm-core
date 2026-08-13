# Decision: GestaltKernelGraph design

**Date:** 2026-07-31 / 2026-08-06
**Status:** Accepted

## 1. Owned dims, single input split, ConfiguredGestaltModality

### Decision

`dim1` and `dim2` are owned fields on `GestaltKernelGraph`, set at construction.
`GestaltConfig` retains only learning-rate and threshold parameters.
`GestaltKernelGraph::tick` takes a single `x: &[f64]` and splits at `self.dim1` internally.
`impl Modality for GestaltKernelGraph` removed — replaced by `ConfiguredGestaltModality`.

### Context

`dim1` and `dim2` define the shape of the input space. A graph with `dim1=4` cannot
meaningfully process a tick with `dim1=2`. Changing them mid-run would corrupt all existing
kernel centroids. They are fixed for the lifetime of the graph — same as kernel dimensionality
in `KernelGraph`.

`GestaltConfig` retains only `sokm`, `kernel`, `cross` — learning rates, thresholds, decay
constants. These may vary across Hoya's training phases. They stay caller-side, consistent with
how `KernelGraph::tick` takes `SokmConfig` and `KernelConfig`.

Owning dims on the graph makes `Modality::tick(&mut self, x: &[f64], input: &ModalInput)`
directly implementable — the graph knows where to split. The two-vector alternative cannot
implement the `Modality` contract without a wrapper that stores `dim1` and does the split.

`impl Modality for GestaltKernelGraph` with `GestaltConfig::default()` was removed — it
silently used wrong decay, wrong thresholds, wrong cross params for any graph not trained with
defaults. `ConfiguredGestaltModality` stores the config and is the correct entry point.

**Alternative rejected:** `dim1`/`dim2` in `GestaltConfig` — conflates structural shape with
runtime tuning; makes `Modality::tick` impossible to implement correctly.

## 2. Field encapsulation — `modal1`, `modal2`, `cross` → `pub(crate)`

### Decision

`modal1`, `modal2`, `cross` changed to `pub(crate)` with read-only `&self` accessors:

```rust
pub fn modal1(&self) -> &KernelGraph<S1, K1>
pub fn modal2(&self) -> &KernelGraph<S2, K2>
pub fn cross_edges(&self) -> &CrossEdgeStore
```

No `&mut` accessors. All mutation goes through `tick()` and `compact()`.
`dim1`/`dim2` remain `pub` — structural, no behavioral invariant.

`compact_with_map(&mut self) -> (Vec<Option<usize>>, Vec<Option<usize>>)` added — runs
`modal1.compact_with_map()`, `modal2.compact_with_map()`, then `cross.reindex()` atomically.
Existing `compact()` delegates to it. `ConfiguredGestaltModality::compact` also delegates —
eliminates the duplicated sequence.

A `#[cfg(test)] pub(crate) fn set_cross_edge_for_test(&mut self, i, j, w)` accessor lets
tests establish cross-edge state without running full tick sequences.

### Context

Two invariant violations were silently possible with `pub` fields:
- `cross.set(i, j, w)` called directly creates an edge at arbitrary weight (not `w_init`)
  and with no tick entry — pruned on next tick.
- `modal1.compact_with_map()` called directly without `cross.reindex()` leaves `cross` with
  stale kernel indices; cross-modal recall returns wrong results.

**Alternative rejected:** `&mut` accessors — gives callers the same bypass power as `pub` fields.

## 3. Drop redundant compute_scores in tick

### Decision

Use `r1.scores` and `r2.scores` directly in the filter chains. No post-tick `compute_scores`
calls.

### Context

`GestaltKernelGraph::tick` called `compute_scores` twice after the two modality ticks — ~768k
wasted FP operations per tick at 1000 kernels × 384 dimensions. `KernelGraph::tick` already
computes Gaussian scores internally and returns them in `KernelTickReport::scores` (Invariant #7).

**Born-on-tick guard required:** `KernelTickReport::scores` is computed pre-growth. A newly grown
kernel is not in `r1.scores` — its score at birth is 1.0 by construction. When `r1.grew`, the
new kernel index is appended explicitly to `activated1` with its class from
`kernels().class_opt(k)`. This matches Invariant #12 — `KernelTickReport::scores` intentionally
excludes the born kernel.
