# sokm-network: N-Modality Cross-Modal Network

## Purpose

`sokm-multimodal` implements Hoya's Gestalt K³ system for exactly **two modalities**.
That is the limit of what Hoya specifies. The two-modality case is a concrete, zero-overhead
type (`GestaltKernelGraph`) and should remain so.

`sokm-network` is a **new crate** that generalises cross-modal associative memory to
**N heterogeneous modalities** with arbitrary directed cross-edge topology. It is designed
as a public API crate: external implementors can bring their own modality backends — anything
that satisfies the `Modality` trait participates in the network, regardless of its internal
representation.

This document records the full design rationale, API surface, code examples, and
dependency graph for future implementation.

**Target crate:** `sokm-multimodal`. No new crate needed — cross-edge primitives
already live there, `GestaltKernelGraph` is the two-modality specialisation,
`ModalNetwork` is the N-modality generalisation. Both belong in the same crate.

---

## Design Constraints

### What changes when you design for external implementors

`sokm-kernel` and `sokm-multimodal` pass config at call time:

```rust
graph.tick(x, class, t, &sokm_cfg, &kernel_cfg, decay)
```

This is correct for a library where the caller owns the config and may change it between
ticks. It is **wrong** for a public trait API: external implementors cannot be expected to
receive configs they do not own. The `Modality` trait therefore inverts this — each modality
owns its config. The network owns only the cross-edge config.

### What the network actually needs from each modality

Not "what does `KernelGraph` expose" — that is the wrong starting point. The network needs:

1. **Score** — given an input vector, what are the kernel activations? Pure, no side effects.
   Used for recall and for computing cross-strengthen inputs.
2. **Tick** — advance one timestep. Returns what activated and with what class labels.
   Scores are threaded out to avoid recomputation by the network layer.
3. **Compact** — remove extinct kernels, return the reindex map so cross edges can follow.

Everything else — `sigma_0`, `theta_k`, `EdgeStore` type, decay policy — is the modality's
private concern. The network does not see it.

### Why not an enum

An enum (`Modality::Default(KernelGraph<...>)`, `Modality::Sparse(KernelGraph<...>)`) works
inside `sokm-core` where all concrete types are known. It is the wrong answer for a public
API crate: adding a new modality backend requires modifying the enum, which is a breaking
change for downstream users. The trait object approach is correct here — the closed-set
constraint is a library boundary problem, not just a performance question.

### Serde

`Box<dyn Modality>` is not serialisable without a type registry (e.g. `typetag`). Rather
than introduce that dependency or magic, `ModalNetwork` is intentionally **not**
`Serialize`/`Deserialize`. The correct pattern is:

- Each modality serialises itself independently (the implementor controls this)
- `CrossEdgeStore` is already serialisable
- The caller owns reconstruction: serialise modalities + cross edges separately,
  rebuild the `ModalNetwork` via `ModalNetworkBuilder`

This is consistent with sokm-core's philosophy: no magic, explicit ownership.

---

## Trait Surface

### `Modality`

```rust
/// Minimal behavioral contract for a modality node in a `ModalNetwork`.
///
/// Implementors own their config, their edge store, and their kernel store.
/// The network sees only this surface.
///
/// # Object safety
/// This trait is object-safe. All methods take `&self` or `&mut self` with
/// no generic parameters and no `Self` return types.
pub trait Modality {
    /// Pure scoring — no side effects.
    ///
    /// Returns `(kernel_idx, score)` for all kernels with score > 0.0.
    /// Used by the network for recall traversal and as input to
    /// `cross_strengthen_deltas`. Must not mutate any state.
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)>;

    /// Advance one tick.
    ///
    /// `x` is the input vector for this modality. `input` carries tick metadata
    /// (class label, tick counter). Separated to avoid a lifetime parameter on
    /// `ModalInput` — see `ModalInput` doc for full rationale.
    ///
    /// The modality applies its own config, decay policy, and growth rules.
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport;

    /// Compact extinct kernels.
    ///
    /// Returns the old→new index map. The network uses this map to reindex
    /// all `CrossEdgeStore` instances that reference this modality.
    /// Must only be called between ticks, never mid-tick.
    fn compact(&mut self) -> Vec<Option<usize>>;

    /// Current number of kernels (including extinct, before compact).
    fn kernel_count(&self) -> usize;

    /// Class label for kernel `i`. `None` if unlabelled.
    ///
    /// Allows the composition layer to interpret recall results without
    /// downcasting — `score()` returns kernel indices but no class labels.
    fn kernel_class(&self, i: usize) -> Option<u32>;
}
```

### `ModalInput` and `ModalityReport`

```rust
/// Metadata for a single modality tick. Does not own or borrow the input vector.
///
/// The input vector `x` is passed separately as `&[f64]` directly in the
/// `Modality::tick` and `ModalNetwork::tick` signatures. Keeping `x` out of
/// this struct avoids a lifetime parameter on `ModalInput`, which would
/// propagate through the entire API surface:
///
/// - `Modality::tick(&mut self, input: &ModalInput<'_>)` — object-safe but
///   requires `'_` annotation everywhere the trait is named.
/// - `ModalNetwork::tick(&mut self, inputs: &[ModalInput<'_>])` — the slice
///   lifetime and the inner borrow lifetime interact, complicating inference
///   at call sites with mixed-lifetime input slices.
///
/// With `x` as a separate parameter the lifetime stays local to the method
/// signature and never touches the struct or the trait bound.
pub struct ModalInput {
    pub class: Option<u32>,
    pub event_time: u64,
}

/// Output from a single modality tick.
///
/// Does not carry a dense score vector. Reasons:
/// - Cross-strengthen uses `activated` (sparse), not scores.
/// - `ModalNetwork::recall` calls `score()` directly — it is pure and does not go
///   through `tick()`.
/// - At 10k kernels, allocating a full `Vec<f64>` every tick per modality is O(kernels)
///   with no consumer inside the network layer. The allocation would be pure waste.
/// - External callers who need per-kernel scores after a tick call `score(x)` themselves.
pub struct ModalityReport {
    /// Activated kernels with their class labels.
    /// Sparse — only kernels with score > 0.0 appear.
    /// Used by the network to compute cross-strengthen deltas.
    pub activated: Vec<(usize, Option<u32>)>,
    pub grew: bool,
    pub newly_extinct: usize,
    /// Echoed from `ModalInput.event_time`. Self-contained record for the composition layer.
    pub event_time: u64,
}
```

---

## The Adapter: `ConfiguredModality<S, K>`

`KernelGraph` passes config at call time. To implement `Modality` for `KernelGraph`,
the config must be stored. `ConfiguredModality` is the adapter that bridges the two worlds
**without modifying sokm-kernel**.

```rust
use sokm::{DecayMode, EdgeStore, Reindex, SokmConfig};
use sokm_kernel::{KernelConfig, KernelGraph, KernelStore, compute_scores};

/// Adapter that wraps a `KernelGraph` with stored config, implementing `Modality`.
///
/// `sokm-kernel` passes config at call time (correct for its design).
/// `sokm-network` requires stored config (correct for a public trait API).
/// `ConfiguredModality` bridges the two without modifying either crate.
pub struct ConfiguredModality<S, K>
where
    S: EdgeStore<usize> + Reindex,
    K: KernelStore,
{
    pub graph: KernelGraph<S, K>,
    pub sokm_cfg: SokmConfig,
    pub kernel_cfg: KernelConfig,
}

impl<S, K> ConfiguredModality<S, K>
where
    S: EdgeStore<usize> + Reindex,
    K: KernelStore + Default,
{
    pub fn new(edges: S, sokm_cfg: SokmConfig, kernel_cfg: KernelConfig) -> Self {
        Self {
            graph: KernelGraph::new(edges, &kernel_cfg),
            sokm_cfg,
            kernel_cfg,
        }
    }
}

impl<S, K> Modality for ConfiguredModality<S, K>
where
    S: EdgeStore<usize> + Reindex,
    K: KernelStore,
{
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)> {
        compute_scores(self.graph.kernels(), x)
            .into_iter()
            .enumerate()
            .filter(|(_, s)| *s > 0.0)
            .collect()
    }

    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self.graph.tick(
            x,
            input.class,
            input.event_time,
            &self.sokm_cfg,
            &self.kernel_cfg,
            DecayMode::Apply,
        );
        // Derive activated (sparse) from the score vector that KernelGraph already
        // computed internally. We do not store or forward the dense score vector —
        // it is not needed by the network layer.
        let activated = report
            .scores
            .iter()
            .enumerate()
            .filter(|(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport {
            activated,
            grew: report.grew,
            newly_extinct: report.newly_extinct,
            event_time: input.event_time,
        }
    }

    fn compact(&mut self) -> Vec<Option<usize>> {
        self.graph.compact_with_map()
    }

    fn kernel_count(&self) -> usize {
        self.graph.kernel_count()
    }
}
```

---

## `ModalNetwork`

```rust
use std::collections::HashMap;
// CrossStore must be in scope for the strengthen/prune/scale_all trait methods
// to resolve on &mut CrossEdgeStore — they are trait methods, not inherent.
use sokm_multimodal::{CrossEdgeStore, CrossSokmConfig, CrossStore, cross_strengthen_deltas};

/// Per-tick summary for the full network.
#[non_exhaustive]
pub struct NetworkTickReport {
    /// One report per modality, in registration order.
    /// Each report is sparse — no dense score vectors.
    pub modalities: Vec<ModalityReport>,
    /// Total cross-modal pairs strengthened this tick, summed over all edges.
    pub cross_strengthened: usize,
    /// Total cross-modal edges pruned this tick, summed over all edges.
    pub cross_pruned: usize,
}

/// N-modality cross-modal associative network.
///
/// Modalities are registered by index (order of `add_modality` calls).
/// Cross edges are directed: `connect(src, dst)` creates a `CrossEdgeStore`
/// from modality `src` to modality `dst`. Both directions must be added
/// explicitly for bidirectional association.
///
/// # Tick order
/// All modalities tick first (parallel in semantics, sequential in execution).
/// Cross-edge strengthen/decay/prune runs after all modalities have ticked.
/// This ensures no modality's tick is influenced by cross-propagation that
/// happened during another modality's tick in the same timestep.
///
/// # Compact
/// Call `compact(idx)` per modality after training phases. The network
/// automatically reindexes all cross edges that reference the compacted modality.
///
/// # Serde
/// `ModalNetwork` is not `Serialize`/`Deserialize`. Serialize each modality
/// and the cross edges independently; reconstruct via `ModalNetworkBuilder`.
pub struct ModalNetwork {
    modalities: Vec<Box<dyn Modality>>,
    /// Directed cross-edge stores. Key: (src_modality_idx, dst_modality_idx).
    cross: HashMap<(usize, usize), CrossEdgeStore>,
    cross_cfg: CrossSokmConfig,
}

impl ModalNetwork {
    pub fn new(cross_cfg: CrossSokmConfig) -> Self {
        Self {
            modalities: Vec::new(),
            cross: HashMap::new(),
            cross_cfg,
        }
    }

    /// Register a modality. Returns its index in the network.
    pub fn add_modality(&mut self, modality: Box<dyn Modality>) -> usize {
        let idx = self.modalities.len();
        self.modalities.push(modality);
        idx
    }

    /// Add a directed cross-edge store from modality `src` to modality `dst`.
    /// Call twice (src→dst and dst→src) for bidirectional association.
    ///
    /// # Panics
    /// Panics if `src` or `dst` is out of bounds.
    pub fn connect(&mut self, src: usize, dst: usize) {
        assert!(src < self.modalities.len(), "src modality index out of bounds");
        assert!(dst < self.modalities.len(), "dst modality index out of bounds");
        assert!(
            !self.cross.contains_key(&(src, dst)),
            "cross edge ({src}, {dst}) already registered"
        );
        self.cross.insert((src, dst), CrossEdgeStore::new());
    }

    pub fn modality_count(&self) -> usize {
        self.modalities.len()
    }

    pub fn cross_edge_count(&self, src: usize, dst: usize) -> usize {
        self.cross.get(&(src, dst)).map(|c| c.edge_count()).unwrap_or(0)
    }

    /// Advance all modalities by one tick, then update all cross edges.
    ///
    /// `xs` and `inputs` must each have exactly one entry per registered modality.
    /// `xs[i]` is the input vector for modality `i`; `inputs[i]` carries its metadata.
    /// Separated to avoid a lifetime parameter on `ModalInput` — see `ModalInput` doc.
    ///
    /// # Panics
    /// Panics if `xs.len()` or `inputs.len()` does not equal `modality_count()`.
    pub fn tick(&mut self, xs: &[&[f64]], inputs: &[ModalInput]) -> NetworkTickReport {
        assert_eq!(xs.len(), self.modalities.len(), "xs length must match modality count");
        assert_eq!(inputs.len(), self.modalities.len(), "inputs length must match modality count");

        // Phase 1: tick all modalities.
        // Reports are collected before any cross-edge update — tick order
        // must not influence cross-strengthen within the same timestep.
        let reports: Vec<ModalityReport> = self
            .modalities
            .iter_mut()
            .zip(xs.iter().zip(inputs.iter()))
            .map(|(m, (x, input))| m.tick(x, input))
            .collect();

        // Phase 2: strengthen, decay, prune all cross edges.
        let mut total_strengthened = 0usize;
        let mut total_pruned = 0usize;

        let decay_factor = (-self.cross_cfg.xi).exp();

        for (&(src, dst), cross) in self.cross.iter_mut() {
            let deltas = cross_strengthen_deltas(
                &reports[src].activated,
                &reports[dst].activated,
                &self.cross_cfg,
            );
            total_strengthened += deltas.len();

            let t = inputs[src].event_time;
            cross.strengthen(&deltas, &self.cross_cfg, t);
            cross.scale_all(decay_factor);

            let pruned_w = cross.prune_below(self.cross_cfg.min_weight);
            let pruned_i = cross.prune_inactive(t, self.cross_cfg.p1);
            total_pruned += pruned_w + pruned_i;
        }

        NetworkTickReport {
            modalities: reports,
            cross_strengthened: total_strengthened,
            cross_pruned: total_pruned,
        }
    }

    /// Compact modality at `idx`, reindexing all cross edges that reference it.
    ///
    /// Must only be called between ticks. Invalidates all kernel indices for
    /// modality `idx` — callers must not hold stale indices across this call.
    pub fn compact(&mut self, idx: usize) {
        // Collect the map first — mutable borrow on modalities[idx] ends here.
        let map = self.modalities[idx].compact();

        // Reindex all cross edges that reference this modality.
        for (&(src, dst), cross) in self.cross.iter_mut() {
            match (src == idx, dst == idx) {
                (true, false) => cross.reindex(&map, &[]),
                (false, true) => cross.reindex(&[], &map),
                (true, true)  => cross.reindex(&map, &map), // self-loop edge store
                (false, false) => {}
            }
        }
    }

    /// Recall: given a cue on modality `src`, propagate through cross edges
    /// to modality `dst`. Returns `(dst_kernel_idx, score)` sorted descending.
    ///
    /// Pure — no side effects, no tick.
    pub fn recall(&self, src: usize, x: &[f64], dst: usize) -> Vec<(usize, f64)> {
        use sokm_multimodal::cross_propagate_soft;

        let src_scores = self.modalities[src].score(x);
        let cross = match self.cross.get(&(src, dst)) {
            Some(c) => c,
            None => return Vec::new(),
        };
        let mut result = cross_propagate_soft(cross, &src_scores, self.cross_cfg.gamma);
        result.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        result
    }

    /// Multi-hop recall: activate `src`, propagate through a chain of modality
    /// indices, return activations at the final modality.
    ///
    /// `path` must start with `src` and contain at least two entries.
    /// Each consecutive pair (path[i], path[i+1]) must have a registered cross edge.
    ///
    /// Pure — no side effects.
    pub fn recall_path(&self, x: &[f64], path: &[usize]) -> Vec<(usize, f64)> {
        use sokm_multimodal::cross_propagate_soft;

        assert!(path.len() >= 2, "path must contain at least two modality indices");

        // Seed: score the first modality in the path.
        let mut current: Vec<(usize, f64)> = self.modalities[path[0]].score(x);

        for window in path.windows(2) {
            let (src, dst) = (window[0], window[1]);
            let cross = match self.cross.get(&(src, dst)) {
                Some(c) => c,
                None => return Vec::new(),
            };
            current = cross_propagate_soft(cross, &current, self.cross_cfg.gamma);
        }

        current.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        current
    }
}
```

---

## `ModalNetworkBuilder`

For reconstruction after deserialisation (since `ModalNetwork` itself is not `Serialize`):

```rust
/// Builder for reconstructing a `ModalNetwork` from independently
/// deserialised components.
pub struct ModalNetworkBuilder {
    network: ModalNetwork,
}

impl ModalNetworkBuilder {
    pub fn new(cross_cfg: CrossSokmConfig) -> Self {
        Self {
            network: ModalNetwork::new(cross_cfg),
        }
    }

    pub fn add_modality(mut self, modality: Box<dyn Modality>) -> Self {
        self.network.add_modality(modality);
        self
    }

    /// Restore a previously serialised cross edge store between src and dst.
    ///
    /// # Panics
    /// Panics if `src` or `dst` is out of bounds.
    pub fn restore_cross(mut self, src: usize, dst: usize, store: CrossEdgeStore) -> Self {
        assert!(src < self.network.modalities.len(), "src modality index out of bounds");
        assert!(dst < self.network.modalities.len(), "dst modality index out of bounds");
        self.network.cross.insert((src, dst), store);
        self
    }

    pub fn build(self) -> ModalNetwork {
        self.network
    }
}
```

---

## Usage Example

```rust
use sokm::{HashEdgeStore, SokmConfig};
use sokm_kernel::{KernelConfig, ConfiguredModality};
use sokm_multimodal::{CrossSokmConfig, ModalNetwork};
use sokm::{ModalInput, Modality};

// --- Build two modalities with different configs ---

// Modality 0: auditory — 16-dimensional, narrow kernels
let audio = ConfiguredModality::new(
    HashEdgeStore::new(),
    SokmConfig::default(),
    KernelConfig { sigma_0: 0.5, theta_k: 0.1, ..KernelConfig::default() },
);

// Modality 1: visual — 64-dimensional, wider kernels
let visual = ConfiguredModality::new(
    HashEdgeStore::new(),
    SokmConfig::default(),
    KernelConfig { sigma_0: 1.5, theta_k: 0.05, ..KernelConfig::default() },
);

// Modality 2: semantic — 32-dimensional
let semantic = ConfiguredModality::new(
    HashEdgeStore::new(),
    SokmConfig::default(),
    KernelConfig::default(),
);

// --- Assemble the network ---

let cross_cfg = CrossSokmConfig {
    require_class_match: true,
    ..CrossSokmConfig::default()
};

let mut net = ModalNetwork::new(cross_cfg);

let audio_idx    = net.add_modality(Box::new(audio));    // 0
let visual_idx   = net.add_modality(Box::new(visual));   // 1
let semantic_idx = net.add_modality(Box::new(semantic)); // 2

// Star topology: audio and visual both connect to semantic (anchor)
net.connect(audio_idx, semantic_idx);
net.connect(semantic_idx, audio_idx);
net.connect(visual_idx, semantic_idx);
net.connect(semantic_idx, visual_idx);

// --- Train ---

for t in 0..20u64 {
    let audio_x:    Vec<f64> = vec![1.0; 16];
    let visual_x:   Vec<f64> = vec![0.5; 64];
    let semantic_x: Vec<f64> = vec![0.8; 32];

    let xs     = [audio_x.as_slice(), visual_x.as_slice(), semantic_x.as_slice()];
    let inputs = [
        ModalInput { class: Some(1), event_time: t },
        ModalInput { class: Some(1), event_time: t },
        ModalInput { class: Some(1), event_time: t },
    ];

    let report = net.tick(&xs, &inputs);
    println!(
        "tick {t}: cross_strengthened={} cross_pruned={}",
        report.cross_strengthened, report.cross_pruned
    );
}

// --- Recall: given audio cue, retrieve semantic activations ---

let audio_cue: Vec<f64> = vec![1.0; 16];
let semantic_results = net.recall(audio_idx, &audio_cue, semantic_idx);
for (kernel_idx, score) in &semantic_results {
    println!("semantic kernel[{kernel_idx}] score={score:.3}");
}

// --- Multi-hop recall: audio → semantic → visual ---

let visual_results = net.recall_path(&audio_cue, &[audio_idx, semantic_idx, visual_idx]);
for (kernel_idx, score) in &visual_results {
    println!("visual kernel[{kernel_idx}] score={score:.3}");
}

// --- Compact after training phase ---

net.compact(audio_idx);
net.compact(visual_idx);
net.compact(semantic_idx);
```

---

## Dependency Graph

```
sokm                (link layer — Hebbian mechanics)
  exports: Modality (trait), ModalInput, ModalityReport, SokmConfig, DecayMode
sokm-kernel         (KernelGraph, KernelStore, KernelUnit — unchanged)
  exports: ConfiguredModality<S,K> (adapter — KernelGraph → Modality)
sokm-multimodal     (extended — adds ModalNetwork alongside GestaltKernelGraph)
  depends on:
    sokm             (Modality, ModalInput, ModalityReport, SokmConfig, DecayMode)
    sokm-kernel      (KernelGraph, KernelConfig, KernelStore, compute_scores,
                      ConfiguredModality)
  new exports (added to lib.rs):
    ModalNetwork         (struct)
    ModalNetworkBuilder  (struct)
    NetworkTickReport    (struct)
  existing exports (unchanged):
    GestaltKernelGraph, ConfiguredGestaltModality
    CrossEdgeStore, CrossStore, CrossSokmConfig
    cross_propagate_soft, cross_strengthen_deltas
```

No new crate. `GestaltKernelGraph` remains the zero-overhead two-modality concrete type.
`ModalNetwork` is the N-modality generalisation — both live in `sokm-multimodal`.

---

## Design Decisions Recorded

**`ModalInput` has no lifetime parameter** — `x: &[f64]` is passed as a separate
parameter to `Modality::tick` and `ModalNetwork::tick` rather than being embedded in
`ModalInput`. If `x` were a field of `ModalInput<'a>`, the lifetime `'a` would propagate
through the trait method signature (`fn tick(&mut self, input: &ModalInput<'_>)`), the
slice type in `ModalNetwork::tick` (`&[ModalInput<'_>]`), and every call site. Rust's
lifetime inference handles `'_` in trait methods correctly, but the annotation burden
and the interaction between the slice lifetime and the inner borrow lifetime complicate
the API surface unnecessarily. Separating `x` from metadata keeps lifetimes local to
method signatures and off the struct entirely.

**`ModalityReport` carries no dense score vector** — `scores: Vec<f64>` was removed.
Cross-strengthen uses `activated` (sparse). Recall calls `score()` directly (pure, no tick).
At 10k kernels, a dense allocation per modality per tick with no consumer is pure waste.
External callers who need scores after a tick call `score(x)` themselves.

**Config ownership inversion** — `sokm-kernel` passes config at call time (correct for its
design). `Modality` stores config (correct for a public trait API). `ConfiguredModality` is
the explicit adapter. This is not a workaround — it is the correct boundary between a
low-level library and a higher-level composition layer.

**No `typetag` / type registry** — `ModalNetwork` is not `Serialize`. Modalities serialise
themselves. The caller owns reconstruction via `ModalNetworkBuilder`. No magic, no hidden
inventory.

**Two-phase tick** — all modalities tick before any cross-edge update. This ensures tick N
for modality A is not influenced by cross-propagation triggered by modality B's tick N in
the same timestep. Semantically equivalent to parallel tick; sequentially safe.

**`compact` borrow safety** — `compact_with_map()` returns an owned `Vec`. The mutable
borrow on `modalities[idx]` ends before `self.cross` is touched. No unsafe, no workaround.

**`recall` is pure** — `score()` on `Modality` is explicitly side-effect-free. Recall never
calls `tick()`. Growth, strengthen, and extinction are tick-only operations.

**`GestaltKernelGraph` is not deprecated** — it is the right type for the two-modality case.
It has no vtable overhead, no stored config, and is fully serialisable. `sokm-network` is
additive, not a replacement.

**Topology is explicit** — `connect(src, dst)` must be called for each directed edge.
The network does not infer topology. Star, clique, chain, and arbitrary DAG topologies
are all expressible. The caller decides.
