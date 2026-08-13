# sokm-multimodal

[![Crates.io](https://img.shields.io/crates/v/sokm-multimodal.svg)](https://crates.io/crates/sokm-multimodal)
[![Docs.rs](https://docs.rs/sokm-multimodal/badge.svg)](https://docs.rs/sokm-multimodal)
[![License](https://img.shields.io/crates/l/sokm-multimodal.svg)](LICENSE-MIT)

Cross-modal associative memory for SOKM (Self-Organizing Kernel Memory).

Implements Hoya's cross-modal extension from Tetsuya Hoya (2005),
*Artificial Mind System: Kernel Memory Approach*, Eqs. 4.1, 4.3, 4.7 \[INFERRED cross-modal extension\].

Builds on [`sokm-kernel`](https://github.com/geronimo-iia/sokm-core/tree/main/crates/sokm-kernel) (kernel layer).

Two levels of composition:

- **`GestaltKernelGraph`** — fast-path for exactly two coupled modalities (Gestalt K³)
- **`ModalNetwork`** — N-modality network with arbitrary directed topology over any `Box<dyn Modality>`

## Background

SOKM modalities are self-organising kernel graphs. Cross-modal Hebbian learning forms directed
edges between kernels of different modalities that co-activate with matching class labels.
Edges strengthen on co-activation, decay each tick, and prune below a weight threshold or after
inactivity.

**`GestaltKernelGraph`** hard-codes exactly two modalities for maximum performance — two
`KernelGraph` instances and one `CrossEdgeStore` in a single `tick()` call.

**`ModalNetwork`** generalises to N modalities: any `Box<dyn Modality>` can be registered and
connected via directed cross edges. Two-phase tick — all modalities tick first, then all cross
edges strengthen/decay/prune — prevents intra-tick order dependency.

## What it does

- **`GestaltKernelGraph`** — two coupled SOKM modalities, bidirectional recall, O(1) reverse-index
- **`ModalNetwork`** — N-modality network (`Box<dyn Modality>`), directed topology, `connect(src, dst)`, two-phase tick
- **`ModalNetwork::maintain()`** — maintenance pass across all modalities (compact → merge_similar → compact) then reindexes all cross edges; caller-driven, not in tick()
- **`ModalNetwork::set_alignment(Option<ClassAlignment>)`** / **`alignment()`** — attach a `ClassAlignment` table; when set and `require_class_match=true`, `cross_strengthen_deltas` uses it to resolve cross-modal class equivalences instead of raw `u32` equality
- **`GestaltKernelGraph::maintain_with_map(cfg) -> (map1, map2)`** — maintenance pass for both modalities; returns composed index maps for external reindexing
- **Cross-modal Hebbian edges** — strengthen on co-activation, decay each tick (`xi`), prune by weight (`min_weight`) or inactivity (`p1`)
- **Multi-hop recall** — `recall(src, x, dst)` single-hop; `recall_path(x, &[a,b,c])` arbitrary chain
- **Topology queries** — `has_connection(src, dst)`, `connections()` iterator over registered edges
- **`ModalNetworkBuilder`** — reconstruct a `ModalNetwork` from independently serialised modalities and edge stores; optionally attach `ModalityDescriptor` metadata via `with_descriptor` and retrieve a `NetworkOntology` via `build_with_ontology`
- **Pluggable `CrossStore`** — `CrossEdgeStore` (HashMap-backed) is the default; implement `CrossStore` for custom backends
- **`GestaltConfig`** — single config bundles `SokmConfig`, `KernelConfig`, `CrossSokmConfig`

## Usage

```toml
[dependencies]
sokm-multimodal = "0.4"
```

### Two modalities — `GestaltKernelGraph`

```rust
use sokm::{DecayMode, HashEdgeStore};
use sokm_multimodal::{DefaultGestaltGraph, GestaltConfig};

let cfg = GestaltConfig::default();
let mut g = DefaultGestaltGraph::new(
    HashEdgeStore::new(),
    HashEdgeStore::new(),
    &cfg,
);

for t in 0..10u64 {
    let report = g.tick(&[1.0, 0.0], &[0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
    println!("tick {t}: cross_strengthened={}", report.cross_strengthened);
}

let results = g.recall_from(&[1.0, 0.0], 0, &cfg);  // src=0 → modal1 cue → modal2 activations
for (kernel_idx, score) in &results {
    println!("modal2 kernel[{kernel_idx}] score={score:.3}");
}
```

### N modalities — `ModalNetwork`

```rust
use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::ConfiguredModality;
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

let cfg = GestaltConfig::default();
let cross_cfg = CrossSokmConfig::default();

let mut net = ModalNetwork::new(cross_cfg);
let audio    = net.add_modality(Box::new(ConfiguredModality::new(
    HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())));
let visual   = net.add_modality(Box::new(ConfiguredModality::new(
    HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())));
let semantic = net.add_modality(Box::new(ConfiguredModality::new(
    HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())));

net.connect(audio, semantic);
net.connect(visual, semantic);

for t in 0..30u64 {
    let inputs = [
        ModalInput { class: Some(1), event_time: t },
        ModalInput { class: Some(1), event_time: t },
        ModalInput { class: Some(1), event_time: t },
    ];
    net.tick(&[&[1.0, 0.0], &[0.5, 0.5], &[0.8, 0.2]], &inputs);
}

// Direct recall: audio cue → semantic activations
let results = net.recall(audio, &[1.0, 0.0], semantic);
for (idx, score) in &results {
    println!("semantic kernel[{idx}] score={score:.3}");
}

// Two-hop recall: audio → semantic → visual (requires connect(semantic, visual))
net.connect(semantic, visual);
let results = net.recall_path(&[1.0, 0.0], &[audio, semantic, visual]);
```

### Building with ontology

```rust
use sokm::{HashEdgeStore, ModalInput, ModalityDescriptor};
use sokm_kernel::ConfiguredModality;
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetworkBuilder};

let cfg = GestaltConfig::default();
let cross_cfg = CrossSokmConfig::default();

let (mut net, ontology) = ModalNetworkBuilder::new(cross_cfg)
    .add_modality(Box::new(ConfiguredModality::new(
        HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())))
    .with_descriptor(ModalityDescriptor { name: "audio".into(), ..Default::default() })
    .add_modality(Box::new(ConfiguredModality::new(
        HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())))
    .with_descriptor(ModalityDescriptor { name: "semantic".into(), ..Default::default() })
    .build_with_ontology();

// Tick and inspect newly_labelled events
let inputs = [
    ModalInput { class: Some(1), event_time: 0 },
    ModalInput { class: Some(1), event_time: 0 },
];
let report = net.tick(&[&[1.0, 0.0], &[0.8, 0.2]], &inputs);
for (modal_idx, kernel_idx, class) in &report.newly_labelled {
    let label = ontology.describe_activation(*modal_idx, Some(*class));
    println!("kernel {kernel_idx} in {label} newly labelled");
}
```

## Features

| Feature | Default | Description |
|---------|---------|-------------|
| `simd`  | off | SIMD scoring via `sokm-kernel/simd` — **not recommended**: the Rust compiler already applies automatic vectorisation at release optimisation level (LLVM); enabling this feature regresses `gestalt_tick` by 10–23% due to codegen layout changes with no measurable gain on recall. |

## CrossSokmConfig parameters

| Field | Default | Description |
|-------|---------|-------------|
| `gamma` | 0.9 | Propagation attenuation factor γ ∈ (0,1] |
| `delta` | 0.05 | Hebbian increment δ per co-activation |
| `w_init` | 0.1 | Initial weight on first strengthen of a new edge |
| `w_max` | 1.0 | Maximum edge weight |
| `min_weight` | 0.001 | Edges below this are pruned each tick |
| `xi` | 0.01 | Decay factor ξ per tick — weight × exp(−ξ) |
| `p1` | None | Inactivity extinction period in ticks (`None` = disabled; `Some(n)` = prune after n inactive ticks) |
| `require_class_match` | true | Only same-class co-activations strengthen; `None`-labelled kernels never strengthen |

## Benchmarks

```bash
cargo bench -p sokm-multimodal
```

Parametrized by `(n, d)` — kernel count × input dimension. Key numbers at n=1000:

| bench | 16d | 358d |
|-------|-----|------|
| `gestalt_tick` | 92 µs | 912 µs |
| `recall_from_modal1` | 5.6 µs | 210 µs |
| `recall_from_modal2` | 5.4 µs | 210 µs |

`recall_from_modal1` and `recall_from_modal2` are symmetric — `CrossEdgeStore` uses a reverse
index (O(1) `sources()` lookup), so reverse recall does not scan all edges.

Additional bench groups:
- `gestalt_tick_sparse` — `SparseEdgeStore` backend (~10–15% slower than Hash for this access pattern)
- `gestalt_tick_no_class_match` — `require_class_match=false` path (no measurable difference at same label set)
- `compact_reindex` — reindex cost vs extinction fraction; scales with survivors, not total edges

## Examples

```bash
cargo run -p sokm-multimodal --example modal_network
```

Three-modality star network (audio + visual → semantic). Training, direct recall, two-hop recall,
compact lifecycle.

```text
tick 10: cross_strengthened=4 cross_pruned=0
tick 20: cross_strengthened=4 cross_pruned=0
tick 30: cross_strengthened=4 cross_pruned=0

audio → semantic: 1 activations
  kernel[0] score=0.891

audio → semantic → visual: 1 activations
  kernel[0] score=0.794

compact done
```

```bash
cargo run -p sokm-multimodal --example convergence
```

Trains two 4D class clusters (class 0: A1↔A2, class 1: B1↔B2) for 500 ticks and verifies
cross-modal recall separates the two classes in both directions.

```text
After 500 ticks:
  modal1 kernels: 2
  modal2 kernels: 2
  cross edges:    2          ← exactly one edge per class pair

recall_from_modal1(A1 cue):
  modal2 kernel[0] score=0.8910   ← correct class-0 target dominates
  modal2 kernel[1] score=0.1206

recall_from_modal1(B1 cue):
  modal2 kernel[1] score=0.8910   ← correct class-1 target dominates
  modal2 kernel[0] score=0.1206

recall_from_modal2(A2 cue):
  modal1 kernel[0] score=0.8910   ← bidirectional: reverse recall also separates

All convergence checks passed.
```

```bash
cargo run -p sokm-multimodal --example compact_lifecycle
```

Shows the full `compact()` lifecycle: grow kernels → let them age out → compact → verify recall
still works → continue training.

```text
=== Phase 1: grow class-1 kernels (ticks 0–19) ===
  m1_kernels=20 m2_kernels=20 cross_edges=20   ← one kernel + one edge per novel input

=== Phase 2: age out class-1 kernels (ticks 20–34) ===
  m1_kernels=21 m2_kernels=21 cross_edges=21   ← class-2 kernel added; class-1 inactive

=== compact() ===
  pruned: modal1=20 modal2=20                  ← 20 extinct kernels removed from each modality
  m1_kernels=1 m2_kernels=1 cross_edges=1      ← only the live class-2 kernel survives

=== recall after compact() ===
  modal1→modal2 results: 1                     ← recall works; indices remapped internally

=== Phase 3: continue training (ticks 35–44) ===
  m1_kernels=1 m2_kernels=1 cross_edges=1

All checks passed.
```

```bash
cargo run -p sokm-multimodal --example kernel_count
```

Reports actual kernel counts and cross-edge counts vs tick count — useful for calibrating bench
fixtures and understanding cross-edge saturation under decay.

```text
ticks=  100: modal1_kernels=  100 modal2_kernels=  100 cross_edges=  100
ticks=  500: modal1_kernels=  500 modal2_kernels=  500 cross_edges=  460
ticks= 1000: modal1_kernels= 1000 modal2_kernels= 1000 cross_edges=  460
ticks= 2000: modal1_kernels= 2000 modal2_kernels= 2000 cross_edges=  460
                                                        ↑ saturates ~460 — decay prunes faster
                                                          than new edges form beyond this density
```

```bash
cargo run -p sokm-multimodal --example ontology
```

Demonstrates `build_with_ontology`, per-modality descriptors, and `NetworkTickReport::newly_labelled`.
Builds a two-modality network (audio + semantic), seeds one unlabelled and one labelled kernel per
modality, then observes class inheritance events reported as `(modal_idx, kernel_idx, class)` triples.

```text
=== Modality ontology ===
  modality 0: audio (domain=Some("acoustic"))
  modality 1: semantic (domain=Some("text"))

tick 4: modal=0 kernel=0 → audio/bark
tick 4: modal=1 kernel=0 → semantic/topic

=== describe_activation ===
  audio/bark
  semantic/topic
  audio/unlabelled
  unknown_99/bark
```

```bash
cargo run -p sokm-multimodal --example class_alignment
```

Demonstrates directed cross-modal class equivalence via `ClassAlignment`. Without alignment,
cross edges do not strengthen when class IDs differ across modalities. After declaring an
equivalence (`audio:1` ≡ `semantic:2`), co-activations produce cross edges normally.

```text
=== Without alignment (class 1 ≠ class 2) ===
  cross_strengthened over 20 ticks: 0
  cross edge count (audio→semantic): 0

=== With alignment (modal 0 class 1 ≡ modal 1 class 2) ===
  cross_strengthened over 20 ticks: 20
  cross edge count (audio→semantic): 1

All checks passed.
```

```bash
cargo run -p sokm-multimodal --example maintain_lifecycle
```

Grows redundant kernels (20 per modality, 361 cross edges), then calls `maintain()` with a
tight `MergeSimilarConfig` threshold to consolidate them. Verifies recall still works after
maintenance and that the cross edge count collapses to 1.

```text
=== Phase 1: grow redundant kernels ===
  audio kernels:    20
  semantic kernels: 20
  cross edges (audio→semantic): 361

=== After maintain() ===
  cross edges (audio→semantic): before=361  after=1
  recall audio→semantic: 1 result(s)

All checks passed.
```

```bash
cargo run -p sokm-multimodal --example eval_cross_modal
```

Cross-modal retrieval benchmark. 10-class synthetic Gaussian data (D=8, σ=0.2),
1000 pairs, 700 train / 300 test, 10 epochs. Reports R@K, MedR, MRR in both directions
vs a random baseline. Asserts both-direction R@1 > 0.5.
Classes are linearly separable by construction — results reflect correct association
under controlled conditions, not generalisation to real-world distributions.

```text
Cross-Modal Retrieval Benchmark
  1000 pairs  700 train  300 test  10 classes  D=8  sigma=0.2
  m0 kernels=64  m1 kernels=65  edges 0→1=412  edges 1→0=412  labelled=129

| Metric | m0→m1 | m1→m0 | random (m0→m1) |
|--------|-------|-------|----------------|
| R@1    | 0.963  | 0.960  | 0.0154          |
| R@5    | 0.963  | 0.960  | 0.0769          |
| R@10   | 0.990  | 0.997  | 0.1538          |
| MedR   | 1.0   | 1.0   | 32.5            |
| MRR    | 0.968  | 0.965  | 0.01538         |

All assertions passed.
```

```bash
cargo run -p sokm-multimodal --example rank_analysis
```

SVD rank diagnostic for `CrossEdgeStore`. Materialises the sparse weight matrix as a
dense `nalgebra::DMatrix`, computes thin SVD, reports numerical rank, effective rank (95%
energy), top singular values, and low-rank ratio. Includes interpretation guidance for when
SVD compression is viable (effective rank / min_dim < 0.3).

```text
=== CrossEdgeStore Rank Analysis ===

  a→b:
    matrix        : 64×65  (edges=412, density=9.90%)
    numerical rank: 10 / 64  (threshold 1e-9)
    effective rank: 10 / 64  (95% energy)
    low-rank ratio: 0.156
    top-10 σ      :  0.9900 …

=== Interpretation ===
Low-rank ratio near 1.0 → full rank (SVD compression not viable).
Low-rank ratio << 1.0  → sparse associative pattern; SVD may compress.
```

```bash
cargo run -p sokm-multimodal --example memory_footprint
```

Analytical `CrossEdgeStore` memory estimate at 1k/10k/100k/500k edges (~99 bytes/edge).

## API

### `ModalNetwork`

| Symbol | Description |
|--------|-------------|
| `ModalNetwork::new(cross_cfg)` | Create empty network |
| `ModalNetwork::add_modality(Box<dyn Modality>)` | Register modality; returns its index |
| `ModalNetwork::connect(src, dst)` | Register directed cross edge; panics if out-of-bounds or duplicate |
| `ModalNetwork::tick(&[&[f64]], &[ModalInput])` | Two-phase tick: all modalities first, cross-strengthen after. Returns `NetworkTickReport` |
| `NetworkTickReport` | `modalities: Vec<ModalityReport>`, `cross_strengthened: usize`, `cross_pruned: usize`, `newly_labelled: Vec<(usize, usize, u32)>` |
| `ModalNetwork::recall(src, x, dst)` | Score `src` with `x`, propagate to `dst`. Returns `(kernel_idx, score)` sorted descending |
| `ModalNetwork::recall_path(x, &[usize])` | Multi-hop recall through a chain of modality indices |
| `ModalNetwork::compact(idx)` | Compact modality at `idx`; reindexes all cross edges referencing it |
| `ModalNetwork::maintain()` | Maintenance pass: calls `maintain()` on every modality, then reindexes all cross edges with composed maps |
| `ModalNetwork::set_alignment(Option<ClassAlignment>)` | Attach a `ClassAlignment` table; when set and `require_class_match=true`, cross-modal strengthen resolves class equivalences via the table instead of raw `u32` equality |
| `ModalNetwork::alignment()` | Read-only access to the attached `ClassAlignment`, if any |
| `ModalNetwork::has_connection(src, dst)` | True if the directed edge is registered |
| `ModalNetwork::connections()` | Iterate over all registered `(src, dst)` pairs |
| `ModalNetworkBuilder::new(cross_cfg)` | Start builder for reconstruction from serialised components |
| `ModalNetworkBuilder::add_modality(...)` | Chain: add a modality |
| `ModalNetworkBuilder::with_descriptor(ModalityDescriptor)` | Chain: attach descriptor to the last-added modality (must follow `add_modality`) |
| `ModalNetworkBuilder::restore_cross(src, dst, CrossEdgeStore)` | Chain: restore a serialised edge store |
| `ModalNetworkBuilder::build()` | Consume builder, return `Result<ModalNetwork, NetworkBuildError>`; `#[must_use]` |
| `ModalNetworkBuilder::build_with_ontology()` | Consume builder, return `Result<(ModalNetwork, NetworkOntology), NetworkBuildError>` |

### `GestaltKernelGraph`

| Symbol | Description |
|--------|-------------|
| `DefaultGestaltGraph::new(edges1, edges2, &cfg)` | Create graph; takes both edge stores by move |
| `GestaltKernelGraph::with_stores(e1, k1, e2, k2, &cfg)` | Create from pre-populated kernel and edge stores |
| `GestaltKernelGraph::tick(x1, x2, class, t, &cfg, decay)` | One learning step: both modalities tick, cross edges strengthen/decay/prune. Returns `GestaltTickReport` |
| `GestaltTickReport` | `modal1: KernelTickReport`, `modal2: KernelTickReport`, `cross_strengthened: usize`, `cross_pruned: usize` |
| `GestaltKernelGraph::recall_from(x, src, &cfg)` | Recall from modality `src` (0 or 1) via cross edges; `src=0` → modal2 activations, `src=1` → modal1 activations; O(1) reverse index for both directions |
| `GestaltKernelGraph::compact()` | Prune extinct kernels in both modalities; reindex cross edges atomically. Returns `(pruned1, pruned2)` |
| `GestaltKernelGraph::compact_with_map()` | Like `compact()` but returns `(map1, map2)` — index remappings for both modalities |
| `GestaltKernelGraph::maintain_with_map(cfg)` | Full maintenance (compact → merge_similar → compact) on both modalities; returns `(map1, map2)` |
| `ConfiguredGestaltModality::maintain()` | `Modality::maintain` impl; wraps `GestaltKernelGraph::maintain_with_map` |
| `GestaltKernelGraph::modal1()` | Read-only access to the modal1 `KernelGraph` |
| `GestaltKernelGraph::modal2()` | Read-only access to the modal2 `KernelGraph` |
| `GestaltKernelGraph::cross_edges()` | Read-only access to the `CrossEdgeStore` |
| `GestaltKernelGraph::cross_edge_count()` | Current number of active cross-modal edges |

### Shared

| Symbol | Description |
|--------|-------------|
| `GestaltConfig` | Bundles `sokm: SokmConfig`, `kernel: KernelConfig`, `cross: CrossSokmConfig` |
| `CrossSokmConfig` | Cross-edge Hebbian parameters — see table above |
| `CrossEdgeStore` | HashMap-backed directed bipartite edge store implementing `CrossStore` |
| `CrossStore` | Trait for custom cross-edge backends |

## Design notes

**`GestaltKernelGraph` vs `ModalNetwork`:** use `GestaltKernelGraph` when you have exactly two
modalities — it is a concrete type with no heap dispatch overhead. Use `ModalNetwork` when you
need more than two modalities or a topology that changes after construction. Both share the same
`CrossEdgeStore` and `CrossSokmConfig`.

**Both modalities share `SokmConfig` and `KernelConfig` in `GestaltKernelGraph`:** the Gestalt
assumption is symmetric learning dynamics. `ModalNetwork` has no such constraint — each
`Box<dyn Modality>` carries its own config.

**`require_class_match=true` (default):** cross-modal edges form only between same-class kernels.
`None`-labelled kernels never participate. Set `require_class_match=false` for unsupervised
cross-modal binding where any two labelled kernels from opposite modalities can co-activate.

**`ClassAlignment` and `require_class_match`:** when modalities label the same concept with different
`u32` ids, raw equality fails to bind them. Attach a `ClassAlignment` via `set_alignment()` to
declare explicit equivalences (`audio:1` ↔ `semantic:7`). `cross_strengthen_deltas` consults it
when `require_class_match=true`. Symmetric binding requires two directed declarations. See
`docs/cross-modal.md` and `docs/decisions/0.4.0/modal-network.md`.

**`compact()` must reindex cross edges:** call `compact()` after training phases to reclaim memory.
In `GestaltKernelGraph`, `compact()` delegates to `compact_with_map()`, which runs both sub-compacts
then `cross.reindex()` atomically — partial compact is not possible. Use `compact_with_map()` directly
when you need the index remapping maps (e.g. to remap external indices).
In `ModalNetwork`, `compact(idx)` reindexes all cross edges where `src==idx` or `dst==idx`.
Cross edges referencing extinct kernel indices are dropped automatically.

**`ModalNetwork` is not `Serialize`:** `Box<dyn Modality>` requires a type registry.
Serialize each modality independently and reconstruct via `ModalNetworkBuilder::restore_cross`.

**`event_time` anchored to src in `ModalNetwork::tick`:** cross-edge strengthen and
`prune_inactive` use `inputs[src].event_time`. In the synchronous case all modalities share the
same value. For async/multi-clock scenarios, staleness is judged from the src
modality's perspective.

## MSRV

Rust 1.95 (stable). No nightly required.

## Reference

Tetsuya Hoya (2005), *Artificial Mind System: Kernel Memory Approach*, Springer.
Eqs. 4.1, 4.3, 4.7 \[INFERRED cross-modal extension\].

## License

MIT OR Apache-2.0
