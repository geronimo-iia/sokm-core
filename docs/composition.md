# Composition Guide

How the `sokm-core` crates fit together from a user perspective.

## The stack

```
sokm-multimodal   GestaltKernelGraph · ModalNetwork · ConfiguredGestaltModality
sokm-emotion      EmotionalKernelGraph · EmotionalConfiguredModality
sokm-kernel       KernelGraph · ConfiguredModality
sokm              Hebbian link mechanics · Modality trait
```

Each layer builds on the one below. A caller using only `sokm-kernel` never touches
`sokm-emotion`. A caller using `ModalNetwork` needs `sokm-multimodal` and at least one
modality adapter from `sokm-kernel` or `sokm-emotion`.

## The `Modality` trait

`sokm::Modality` is the object-safe contract that every modality adapter satisfies:

```rust
pub trait Modality {
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)>;
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport;
    fn compact(&mut self) -> Vec<Option<usize>>;
    fn maintain(&mut self) -> Vec<Option<usize>>;
    fn kernel_count(&self) -> usize;
    fn kernel_class(&self, i: usize) -> Option<u32>;
}
```

`score` is pure — no state change. `tick` advances the modality one step. `compact`
prunes extinct kernels and returns a reindex map (`None` = extinct, `Some(j)` = new
index). `maintain` runs compact + optional merge_similar + compact, returning the
composed index map. `kernel_class` returns the class label of kernel `i`, or `None` if unlabelled.

`ModalInput` carries what the modality needs from the caller per tick:

```rust
pub struct ModalInput {
    pub class: Option<u32>,   // class label for this input, None = unlabelled
    pub event_time: u64,      // temporal coordinate for Hebbian and prune bookkeeping
}
```

`ModalityReport` is what the modality returns. Construct via `ModalityReport::new(...)`:

```rust
// fields (read freely; construct via ModalityReport::new outside sokm crate)
pub struct ModalityReport {
    pub activated: Vec<(usize, Option<u32>)>, // (kernel_idx, class)
    pub grew: bool,
    pub newly_extinct: usize,
    pub newly_labelled: Vec<(usize, u32)>,    // (kernel_idx, class) — inherited this tick
    pub event_time: u64,                       // echoed from input
}
```

`event_time` is echoed back so the composition layer has self-contained records —
it does not need to correlate input and output externally.

## Four adapters

### `ConfiguredModality` (`sokm-kernel`)

Wraps a `KernelGraph` with stored `SokmConfig` + `KernelConfig`. The simplest adapter.

```rust
use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::{ConfiguredModality, KernelConfig};
use sokm::SokmConfig;

let m = ConfiguredModality::new(
    HashEdgeStore::new(),
    SokmConfig::default(),
    KernelConfig::default(),
);
```

Use when: pure kernel learning, no emotion, no cross-modal binding.

### `EmotionalConfiguredModality` (`sokm-emotion`)

Wraps `EmotionalKernelGraph` with a mutable `e_target` field. The caller controls the
emotional valence of each tick — useful for Hoya's HA-GRNN training phases where
`e_target` changes between phases.

```rust
use sokm_emotion::{EmotionalConfiguredModality, EmotionalKernelGraph, EmotionalGraphConfig};
use sokm::HashEdgeStore;

let graph = EmotionalKernelGraph::new(HashEdgeStore::default(), EmotionalGraphConfig::default());
let mut m = EmotionalConfiguredModality::new(graph, [0.5, 0.0]); // initial e_target: positive valence

// Change valence per phase — e_target is a public field
m.e_target = [0.0, -1.0]; // shift to relief phase
```

`impl Modality for EmotionalKernelGraph` also exists (direct, no adapter) — uses
`emotion.optimal` as `e_target`. Use the direct impl when `e_target` is fixed; use
`EmotionalConfiguredModality` when it varies.

### `ConfiguredGestaltModality` (`sokm-multimodal`)

Wraps a `GestaltKernelGraph` as a single `Modality`. Input vector is split at `dim1`
internally — the adapter presents a unified interface over a two-modality graph.

```rust
use sokm_multimodal::{ConfiguredGestaltModality, GestaltConfig};

let m = ConfiguredGestaltModality::new(graph, GestaltConfig::default());
```

Use when: you need a two-modality cross-modal unit as a building block inside a larger
`ModalNetwork`, or as a standalone `Box<dyn Modality>`.

### `ModalNetwork` (`sokm-multimodal`)

N modalities with arbitrary directed topology. Takes `Box<dyn Modality>` — any adapter
above can be a node.

```rust
use sokm_multimodal::ModalNetwork;

let mut net = ModalNetwork::new(cross_cfg);
let audio    = net.add_modality(Box::new(ConfiguredModality::new(...)));
let semantic = net.add_modality(Box::new(ConfiguredModality::new(...)));
net.connect(audio, semantic);
```

`ModalNetwork` is not itself a `Modality` — it is the terminal composition layer for
the synchronous case.

## Choosing an adapter

| Situation | Adapter |
|-----------|---------|
| Single modality, no emotion | `ConfiguredModality` |
| Single modality, with emotion, fixed valence | `impl Modality for EmotionalKernelGraph` |
| Single modality, with emotion, phase-varying valence | `EmotionalConfiguredModality` |
| Two modalities, cross-modal binding, as a unit | `ConfiguredGestaltModality` |
| Two modalities, standalone fast path | `GestaltKernelGraph` direct |
| N ≥ 2 modalities, arbitrary topology | `ModalNetwork` |

## Composing modalities into `ModalNetwork`

Any `Box<dyn Modality>` can be a node — including `ConfiguredGestaltModality`. This
means a two-modality Gestalt sub-network can itself be a node in a larger network:

```rust
let gestalt_node = ConfiguredGestaltModality::new(gestalt_graph, gestalt_cfg);
let semantic     = ConfiguredModality::new(...);

let mut net = ModalNetwork::new(cross_cfg);
let g = net.add_modality(Box::new(gestalt_node));
let s = net.add_modality(Box::new(semantic));
net.connect(g, s);
```

Cross edges connect at the `Modality` level — kernel indices inside the gestalt node
are opaque to `ModalNetwork`. Recall propagates through the gestalt node's combined
score output.

## Serialization and reconstruction

`ModalNetwork` is not `Serialize`. `Box<dyn Modality>` requires a type registry.

The intended pattern is:

1. Serialize each modality independently (if `serde` feature enabled on its crate).
2. Serialize each `CrossEdgeStore` (also requires `serde` feature on `sokm-multimodal`).
3. Record the topology — use `net.connections()` to enumerate `(src, dst)` pairs.
4. Reconstruct via `ModalNetworkBuilder`:

```rust
use sokm_multimodal::ModalNetworkBuilder;

let net = ModalNetworkBuilder::new(cross_cfg)
    .add_modality(Box::new(restored_modality_0))
    .add_modality(Box::new(restored_modality_1))
    .restore_cross(0, 1, restored_edge_store)
    .build();
```

`restore_cross` only inserts the `CrossEdgeStore` — it does not call `connect`.
The topology is implied by which `restore_cross` calls are made.

## compact() lifecycle

Compact prunes extinct kernels and reindexes. In `ModalNetwork`, call `compact(idx)`
per modality — the network handles cross-edge reindexing automatically for all edges
referencing that modality.

```rust
// After a training phase — compact each modality in any order.
for idx in 0..net.modality_count() {
    net.compact(idx);
}
```

Only call `compact` between ticks, never during. See `docs/invariants.md` invariants
#2 and #11.

## maintain() lifecycle

`maintain()` is a higher-level maintenance pass that combines compaction and optional
kernel consolidation (`merge_similar`). It is caller-driven — never called inside `tick()`.

```rust
// Call between ticks: after a training phase, every N ticks, or before checkpointing.
net.maintain();
```

`ModalNetwork::maintain()`:
1. Calls `maintain()` on every registered modality (compact → merge_similar → compact).
2. Reindexes all cross edges using the composed index maps from each modality.

Cross-edge indices are valid again after `maintain()` returns. No cross-edge data is lost
unless a kernel was extinct (weight = 0) or merged into another kernel.

**Trait method:** `Modality::maintain(&mut self) -> Vec<Option<usize>>` — all adapters
implement this. The returned map is the composed M1∘M2 index map (pre-merge compact ∘
post-merge compact). `ModalNetwork::maintain()` consumes these maps to reindex cross edges.

Configure merge behaviour via `KernelConfig::merge_similar: Option<MergeSimilarConfig>`.
`None` (default) means `maintain()` only compacts — no merge scan. See
`docs/configuration.md` for `MergeSimilarConfig` and `docs/algorithm.md` §13.

## event_time contract

All modalities in a synchronous `ModalNetwork::tick` call receive independent
`ModalInput` values — including independent `event_time` values. For the synchronous
case, pass the same `event_time` to all modalities. Cross-edge `prune_inactive` uses
the src modality's `event_time` as the clock (see `docs/invariants.md` for the
asymmetry note, and `docs/cross-modal.md` for calibration).

For the async case, modalities tick independently and `event_time` diverges.
The synchronous `tick()` is the special case where all `event_time` values are equal.
