# Improvement: KernelGraph::tick Parameter Grouping

**Status:** Proposed. No plan yet.

## Problem

`KernelGraph::tick` takes 6 non-`self` parameters:

```rust
pub fn tick(
    &mut self,
    x: &[f64],
    class: Option<u32>,
    current_tick: u64,
    sokm_cfg: &SokmConfig,
    kernel_cfg: &KernelConfig,
    decay: DecayMode,
) -> KernelTickReport
```

`sokm_cfg` and `kernel_cfg` are both `&Config` references. They are positionally
adjacent and have the same type shape — a caller who swaps them gets a compile
error only if the types differ, but both are distinct structs so the swap would
compile and produce wrong behavior silently.

`current_tick`, `sokm_cfg`, `kernel_cfg`, and `decay` are always passed together.
They form a logical unit: "the context for this tick". There is no call site that
passes one without the others.

## Goal

Introduce a `tick_with` variant or a `TickContext` struct that groups the
non-input parameters, reducing call-site noise and preventing parameter swap bugs.

The preferred approach is an additive `tick_with` variant rather than replacing
`tick` — this avoids breaking all existing call sites in a single change:

```rust
pub struct KernelTickContext<'a> {
    pub class: Option<u32>,
    pub current_tick: u64,
    pub sokm_cfg: &'a SokmConfig,
    pub kernel_cfg: &'a KernelConfig,
    pub decay: DecayMode,
}

pub fn tick_with(&mut self, x: &[f64], ctx: &KernelTickContext<'_>) -> KernelTickReport
```

The existing `tick` can delegate to `tick_with` or be deprecated.

## Scope

`crates/sokm-kernel/src/graph.rs` — new method only. Existing `tick` signature
unchanged in the first pass. All internal callers (`sokm-multimodal`, `sokm-emotion`,
`sokm-memory`) migrate in a follow-on.

## Notes

`GestaltKernelGraph::tick` already bundles sub-configs into `GestaltConfig` —
this is the same pattern applied one layer down.

`ConfiguredModality` already stores `sokm_cfg` and `kernel_cfg` and calls `tick`
with them — it is the natural place to adopt `tick_with` once the variant exists.
