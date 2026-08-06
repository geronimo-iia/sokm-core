# Decision: KernelTickParams — parameter grouping for KernelGraph::tick

**Date:** 2026-08-06
**Status:** Implemented (`83c9606`)

## Context

`KernelGraph::tick` had 6 non-`self` parameters:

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

`sokm_cfg` and `kernel_cfg` are both `&Config` references, positionally adjacent. A caller swapping them compiles silently and produces wrong behavior. `current_tick`, `sokm_cfg`, `kernel_cfg`, and `decay` are always passed together — every call site in the codebase passes all four, never a subset.

`GestaltKernelGraph::tick` called `modal1.tick` and `modal2.tick` with the same four values:

```rust
let r1 = self.modal1.tick(x1, class, current_tick, &cfg.sokm, &cfg.kernel, decay);
let r2 = self.modal2.tick(x2, class, current_tick, &cfg.sokm, &cfg.kernel, decay);
```

## Decision

Introduce `KernelTickParams<'a>` grouping the four constant-per-loop parameters. `class` stays as a direct argument — it is per-activation input, not a tick-level config parameter.

```rust
pub struct KernelTickParams<'a> {
    pub current_tick: u64,
    pub sokm_cfg: &'a SokmConfig,
    pub kernel_cfg: &'a KernelConfig,
    pub decay: DecayMode,
}

pub fn tick(
    &mut self,
    x: &[f64],
    class: Option<u32>,
    params: &KernelTickParams<'_>,
) -> KernelTickReport
```

Signature changed in place — no `tick_with` additive variant. All call sites migrated in a single compiler-guided pass (93 test sites, 4 production callers, 1 example file).

## Alternatives Rejected

**`tick_with` additive variant** — leaves two signatures forever. Tests keep using the old form; production code migrates. Dead weight indefinitely.

**Including `class` in `KernelTickParams`** — `class` varies per activation; the other four are constant across a tick loop. Mixing them forces callers to reconstruct or mutate the struct between calls.

## Consequences

- Callers construct `KernelTickParams` once per tick loop and pass by reference to each activation. `ConfiguredModality`, `GestaltKernelGraph`, and `EmotionalKernelGraph` all benefit.
- `GestaltKernelGraph::tick` builds one `KernelTickParams` and passes the same reference to both `modal1.tick` and `modal2.tick` — impossible to diverge `sokm_cfg`/`kernel_cfg` between the two modalities by accident.
- `#[non_exhaustive]` not added to `KernelTickParams` — it is a parameter bag, not an event type; exhaustive construction is the correct API.

## Test helper

A `tp<'a>(...)` helper was added inside `#[cfg(test)]` in `sokm-kernel/src/graph.rs` to reduce per-test noise across 93 sites. Requires explicit lifetime annotation — inferred `'_` is rejected at a function definition site.
