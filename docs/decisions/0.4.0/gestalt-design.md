# Decision: GestaltKernelGraph design — owned dims, single input, configured adapter

**Date:** 2026-07-31
**Status:** accepted

## Context

Three related decisions were made together. They form one coherent design.

## 1. dims are structural — owned by the graph

`dim1` and `dim2` define the shape of the input space. A graph with `dim1=4` cannot
meaningfully process a tick with `dim1=2`. Changing them mid-run would corrupt all
existing kernel centroids. They are fixed for the lifetime of the graph — the same
way kernel dimensionality is fixed in `KernelGraph`.

`dim1` and `dim2` are owned fields on `GestaltKernelGraph`, set at construction:

```rust
GestaltKernelGraph::new(edges1, edges2, dim1, dim2, &cfg)
```

`GestaltConfig` retains only `sokm`, `kernel`, `cross` — learning rates, thresholds,
decay constants. These may vary across Hoya's training phases. They stay caller-side,
consistent with how `KernelGraph::tick` takes `SokmConfig` and `KernelConfig`.

## 2. single input vector — split internally

`GestaltKernelGraph::tick` takes a single `x: &[f64]` and splits at `self.dim1`
internally. This follows directly from dims being owned: the graph knows where to split.

The alternative — two separate vectors `x1` and `x2` — cannot implement
`Modality::tick(&mut self, x: &[f64], input: &ModalInput)` without a wrapper that
stores `dim1` and does the split. Owning dims on the graph eliminates the wrapper
and makes the `Modality` contract implementable directly.

## 3. ConfiguredGestaltModality — stored config at the Modality boundary

`GestaltKernelGraph::tick` takes config at call time — correct for a low-level
primitive. At the `Modality` boundary, each implementor owns its config.
`ConfiguredGestaltModality` bridges the two:

```rust
pub struct ConfiguredGestaltModality<S1, S2, K1, K2> {
    pub graph: GestaltKernelGraph<S1, S2, K1, K2>,
    pub cfg: GestaltConfig,
}
```

`impl Modality for GestaltKernelGraph` is removed. A direct impl would silently use
`GestaltConfig::default()` — wrong decay, wrong thresholds, wrong cross params for
any graph not trained with defaults. `ConfiguredGestaltModality` is the correct entry
point when using `GestaltKernelGraph` through the `Modality` trait.

This mirrors `ConfiguredModality` in `sokm-kernel` exactly.

## What was rejected

**`dim1`/`dim2` in `GestaltConfig`** — conflates structural shape with runtime tuning.
Forces callers to carry structural state in a runtime config. Makes `Modality::tick`
impossible to implement correctly without fabricating a throwaway config that silently
discards all runtime params and assumes equal halves.

**`impl Modality for GestaltKernelGraph` with `GestaltConfig::default()`** — silent
correctness bug. Any caller using the `Modality` trait gets default learning rates
regardless of how the graph was constructed and trained.
