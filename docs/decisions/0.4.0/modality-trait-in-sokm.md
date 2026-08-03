# Decision: `Modality` trait lives in `sokm`

**Date:** 2026-07-30
**Status:** accepted

## Context

`sokm-multimodal` implements Hoya's Gestalt K³ for exactly two modalities — a concrete,
zero-overhead type. Two use cases require composing modalities beyond this fixed structure:

**Hoya HA-GRNN multi-layer LTM** — Hoya (2005) specifies three LTM layers with distinct
roles (Eq 10.3, p.246):
- LTM1: intuition — class-agnostic, highest weight `v_1`
- LTM2: per-class associative memory — one `EmotionalKernelGraph` per class
- LTM3: per-class detailed memory — one `EmotionalKernelGraph` per class

Each layer is an `EmotionalKernelGraph` instance. The output combiner operates across
all layers: `o_NET = max(v_i · o_LTMi)`. The 5-phase training scheduler routes inputs
to different layers at different phases, and varies `e_target` across phases. A shared
behavioral contract lets the scheduler and output combiner operate on any layer without
knowing its internal structure.

**Dynamic composition** — upper layers that coordinate multiple modality instances
need a stable contract to interact with each one without coupling to its internal
representation. A trait object is the correct representation when the set of modalities
is not fixed at compile time.

Both use cases require the same thing: a minimal behavioral contract that any modality
implementation satisfies, independent of its internal representation.

## The `Modality` design

A modality is anything that can:

1. **Score** — given an input vector, return sparse kernel activations. Pure, no side effects.
2. **Tick** — advance one timestep, return what activated and whether the graph grew.
3. **Compact** — remove extinct kernels, return the reindex map.
4. **Report its size** — current kernel count.

```rust
pub trait Modality {
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)>;
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport;
    fn compact(&mut self) -> Vec<Option<usize>>;
    fn kernel_count(&self) -> usize;
}

pub struct ModalInput {
    pub class: Option<u32>,
    pub tick: u64,
}

pub struct ModalityReport {
    pub activated: Vec<(usize, Option<u32>)>,  // sparse
    pub grew: bool,
    pub newly_extinct: usize,
}
```

**`ModalInput` has no lifetime** — `x: &[f64]` is passed as a separate parameter to
`tick`, not embedded in `ModalInput`. If `x` were a field of `ModalInput<'a>`, the
lifetime would propagate through every trait method signature and call site. Keeping
`x` separate keeps lifetimes local to method signatures and off the struct entirely.

**`ModalityReport` carries no dense score vector** — cross-strengthen uses `activated`
(sparse). Recall calls `score()` directly (pure, no tick). At 10k kernels, a dense
`Vec<f64>` per tick per modality with no consumer is pure waste.

**`score` is pure** — no side effects, never calls `tick`. Growth, strengthen, and
extinction are tick-only operations. Recall never triggers a tick.

**Implementors own their config** — `KernelGraph` and `EmotionalKernelGraph` pass config
at call time, which is correct for low-level primitives. At the `Modality` boundary,
each implementor stores its own config. The `Modality` trait has no config parameters.
See `emotional-configured-modality.md` for how `e_target` is handled across Hoya's
training phases.

## Where `Modality` lives

`Modality`, `ModalInput`, and `ModalityReport` are defined in `sokm` — the foundational
crate.

## Why `sokm`

`sokm` defines the foundational behavioral contracts of the system: `EdgeStore`,
`SokmConfig`, `DecayMode`, link lifecycle operations. These are not kernel-specific —
they are the primitives that any SOKM-family implementation depends on.

`Modality` is at the same level of abstraction: a behavioral contract with no
kernel-specific types in its signature. It belongs at the foundation.

Every crate in the workspace already depends on `sokm`. Placing `Modality` there
introduces zero new dependency edges anywhere.

## Alternatives considered

**`sokm-kernel`** — rejected. `sokm-kernel` implements one specific kind of modality —
Gaussian kernel memory. Placing the trait there would imply that a modality is defined
by what `KernelGraph` does. Wrong abstraction boundary. A future implementor unrelated
to kernel memory would still depend on `sokm-kernel` just to get the trait.

**Thin `sokm-modality` crate** — valid but unnecessary. A crate containing only the
trait and two structs with no dependencies is correct in principle (the `embedded-hal`
pattern). But `sokm` already exists, already has no implementation-specific content at
its core, and is already a dependency of every crate in the workspace. Adding a new crate
for three types solves a problem that `sokm` already solves.

## Consequences

- `sokm-kernel` can implement `Modality` via a `ConfiguredModality<S,K>` adapter
  (config stored, not passed at call time).
- `sokm-emotion` can implement `Modality` directly on `EmotionalKernelGraph`, and via
  `EmotionalConfiguredModality` for phase-driven `e_target` variation.
- Upper layers composing multiple `EmotionalKernelGraph` instances (Hoya HA-GRNN
  multi-layer LTM, agent-based observers) operate through `&dyn Modality` without
  depending on kernel or emotion internals.
- The dependency graph remains acyclic:

```
sokm                ← Modality, ModalInput, ModalityReport
sokm-kernel         depends on: sokm
sokm-emotion        depends on: sokm-kernel, sokm
sokm-multimodal     depends on: sokm-kernel, sokm
```
