# Decision: Modality contract design

**Date:** 2026-07-30 / 2026-08-11
**Status:** Accepted

## 1. `Modality` trait lives in `sokm`

### Context

`sokm-multimodal` implements Hoya's Gestalt K³ for exactly two modalities — a concrete,
zero-overhead type. Two use cases require composing modalities beyond this fixed structure:

**Hoya HA-GRNN multi-layer LTM** — Hoya (2005) specifies three LTM layers with distinct
roles (Eq 10.3, p.246):
- LTM1: intuition — class-agnostic, highest weight `v_1`
- LTM2: per-class associative memory — one `EmotionalKernelGraph` per class
- LTM3: per-class detailed memory — one `EmotionalKernelGraph` per class

Each layer is an `EmotionalKernelGraph` instance. The output combiner operates across all
layers: `o_NET = max(v_i · o_LTMi)`. The 5-phase training scheduler routes inputs to
different layers at different phases, and varies `e_target` across phases. A shared
behavioral contract lets the scheduler and output combiner operate on any layer without
knowing its internal structure.

**Dynamic composition** — upper layers that coordinate multiple modality instances need a
stable contract to interact with each one without coupling to its internal representation.
A trait object is the correct representation when the set of modalities is not fixed at
compile time.

### Decision

`Modality`, `ModalInput`, and `ModalityReport` live in `sokm` — the foundational crate.

`sokm` defines the foundational behavioral contracts: `EdgeStore`, `SokmConfig`, `DecayMode`,
link lifecycle operations. `Modality` is at the same level of abstraction — a behavioral
contract with no kernel-specific types in its signature. Every crate in the workspace already
depends on `sokm`, so placement there introduces zero new dependency edges.

A modality is anything that can: **score** (pure, no side effects), **tick** (advance one
timestep, return report), **compact** (remove extinct kernels, return reindex map), and
**report its size**.

`ModalInput` has no lifetime — `x: &[f64]` is passed as a separate parameter to `tick`,
not embedded in `ModalInput`. If `x` were a field of `ModalInput<'a>`, the lifetime would
propagate through every trait method signature and call site.

`ModalityReport` carries no dense score vector — cross-strengthen uses `activated` (sparse).
Recall calls `score()` directly (pure, no tick). At 10k kernels, a dense `Vec<f64>` per tick
per modality with no consumer is pure waste.

**Alternatives rejected:**
- `sokm-kernel` — wrong boundary. A future modality unrelated to kernel memory would still
  depend on `sokm-kernel` just to get the trait.
- Thin `sokm-modality` crate — valid in principle but unnecessary; `sokm` already contains
  no implementation-specific content and is a dependency of every crate.

## 2. `ModalInput.tick` → `event_time`; `ModalityReport.event_time` echoed

### Decision

Rename `ModalInput.tick: u64` to `ModalInput.event_time: u64`. Add `event_time: u64` to
`ModalityReport` — echoed from the input.

### Context

`ModalInput.tick` was serving two roles simultaneously:
1. Internal Hebbian counter — passed to `KernelGraph::tick` for decay, prune, `last_active`.
2. Temporal coordinate for cross-modal binding — must be comparable across modalities.

In the synchronous case these are the same value. In the async/agent case they diverge: each
modality maintains its own internal Hebbian clock, but the temporal coordinate for binding must
be a shared event time comparable across modalities.

`ModalityReport` previously had no timestamp. The composition layer had to correlate input
and output externally — fragile when modalities tick independently. Adding `event_time` to the
report makes each record self-contained.

**Breaking:** `ModalInput { tick: ... }` call sites must rename the field to `event_time`.

## 3. `newly_labelled` event surface

### Decision

Change `KernelTickReport::newly_labelled` from `usize` (count) to `Vec<(usize, u32)>`
(kernel-index + class pairs). Propagate through `ModalityReport` and `NetworkTickReport`.

| Type | Before | After |
|---|---|---|
| `KernelTickReport` | `newly_labelled: usize` | `newly_labelled: Vec<(usize, u32)>` |
| `ModalityReport` | absent | `newly_labelled: Vec<(usize, u32)>` |
| `NetworkTickReport` | absent | `newly_labelled: Vec<(usize, usize, u32)>` |

`NetworkTickReport` uses a triple `(modal_idx, kernel_idx, class)` — kernel indices are
per-modality and would collide without the modality discriminant.

### Context

Before this change, only the count of inheritance events was returned — callers could not
determine which kernels were newly labelled or what class they inherited. This meant `sokm-store`
could not update its `kernel_class` table after inheritance events.

`Vec<(kernel_idx, class)>` is the minimal representation that answers both questions without
requiring callers to cross-reference `kernel_class(i)` after the tick.

`#[non_exhaustive]` added to `ModalityReport` in the same commit as the new field, with a
`ModalityReport::new(...)` constructor — exhaustive struct literal construction is forbidden
by `#[non_exhaustive]`.

**Known accepted limitation:** `ConfiguredGestaltModality` concatenates both sub-modality
vecs with modal2 kernel indices offset by `modal1.kernel_count()`. Sub-modality of origin is
not recoverable. Consumers needing exact sub-kernel identity must use `ModalNetwork` with two
separate nodes.

## 4. `Modality: Send + Sync`

### Decision

Add `+ Send + Sync` supertraits to `Modality` and `GlobalEmotionPolicy`:

```rust
pub trait Modality: Send + Sync { ... }
pub trait GlobalEmotionPolicy: Send + Sync { ... }
```

`static_assertions::assert_impl_all!` checks added for four concrete types. Four `impl` blocks
required explicit `where S: Send + Sync` bounds where the generic edge-store type was not
already bounded.

**Breaking:** any `impl Modality for Foo` where `Foo` is not `Send + Sync` fails to compile.
Acceptable — the library's target use is multi-threaded inference pipelines.

**Alternative rejected:** document instead — documentation does not catch breakage at the call
site. A supertrait makes the requirement structural and compiler-checked.

## 5. serde as unconditional dependency

### Decision

Promote serde to a hard (unconditional) dependency across all four crates:
- `serde` with `features = ["derive"]` moved from optional to `[dependencies]` in every crate
- `rmp-serde` moved to `[dev-dependencies]` everywhere (only used in roundtrip tests)
- All 43 `#[cfg_attr(feature = "serde", derive(...))]` guards replaced with direct `#[derive(serde::Serialize, serde::Deserialize)]`
- `serde` feature key removed from all `[features]` tables

**Breaking:** downstream `Cargo.toml` entries with `features = ["serde"]` get "unknown feature"
— must remove the feature key.

**Alternative rejected:** keep feature-gated — serde macros are compile-time only; there is no
runtime cost unless a type is actually serialized. The ergonomic cost of 43 scattered guards
outweighed the theoretical benefit.
