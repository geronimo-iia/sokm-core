# sokm

[![Crates.io](https://img.shields.io/crates/v/sokm.svg)](https://crates.io/crates/sokm)
[![Docs.rs](https://docs.rs/sokm/badge.svg)](https://docs.rs/sokm)
[![License](https://img.shields.io/crates/l/sokm.svg)](LICENSE-MIT)

Hebbian link mechanics and modality contract for SOKM (Self-Organizing Kernel Memory) — decay, strengthen, prune, propagate over a sparse weighted graph, plus the `Modality` trait that all SOKM modality implementations satisfy.

Implements the link-weight layer from Tetsuya Hoya (2005),
*Artificial Mind System: Kernel Memory Approach*.

This crate is the foundation layer. For kernel units and growth, see
[`sokm-kernel`](https://github.com/geronimo-iia/sokm-core/tree/main/crates/sokm-kernel).

## What it does

- **Decay** — all edge weights decay by `exp(-ξ)` each tick [Hoya Eq. 4.1]
- **Strengthen** — co-activated node pairs reinforce their edge [Hoya Eqs. 4.6–4.7]
- **Prune** — removes edges below a weight floor or inactive beyond `p1` ticks [Hoya §4]
- **Propagate** — spreads activation through the graph, binary or soft [Hoya Eqs. 4.3–4.4]
- **`tick`** — runs all four steps in one call; `DecayMode::Skip` bypasses decay (use for bulk import); `DecayMode::Freeze` exits immediately with no strengthen, decay, or prune (use for inference-time read-only ticks)
- **`Modality` trait** — object-safe contract for any SOKM modality: `score`, `tick`, `compact`, `maintain`, `kernel_count`, `kernel_class`; `Send + Sync` — `Box<dyn Modality>` is thread-safe
- **`ModalInput`** — `{ class: Option<u32>, event_time: u64 }` — input to `Modality::tick`
- **`ModalityReport`** — `{ activated, grew, newly_extinct, newly_labelled, event_time }` — output of `Modality::tick`; `#[non_exhaustive]`, construct via `ModalityReport::new`
- **`ClassRegistry`** — human-readable name map for class `u32` ids; advisory, never in hot path
- **`ClassEntry`** — one named concept: `name`, `description`, `created_tick`
- **`ModalityDescriptor`** — human-readable metadata for one modality namespace: `name`, `description`, `domain`, `input_dim`
- **`NetworkOntology`** — index-aligned registry for a `ModalNetwork`: `Vec<ModalityDescriptor>` + per-modality `Vec<ClassRegistry>`; `classes_for(modal_idx)` / `classes_for_mut(modal_idx)` accessors; serializable independently of the network
- **`ClassAlignment`** / **`ClassAlignmentKey`** — directed cross-modal class equivalence table (`HashSet<ClassAlignmentKey>`); declare `(src_modal, src_class) → (dst_modal, dst_class)` equivalences; consulted by `cross_strengthen_deltas` when `require_class_match=true`

## Usage

```toml
[dependencies]
sokm = "0.4"
```

### Hebbian link mechanics

```rust
use sokm::{DecayMode, HashEdgeStore, SokmConfig, tick};
use sokm::EdgeStore;

let mut store: HashEdgeStore<u32> = HashEdgeStore::new();
let cfg = SokmConfig::default();

// Present two co-activated nodes at tick 1
let activated = vec![(0u32, 1.0), (1, 0.8)];
let report = tick(&mut store, &activated, 1, &cfg, DecayMode::Apply);

assert_eq!(report.strengthened, 1);
println!("strengthened: {}, pruned: {}", report.strengthened, report.pruned);
```

### `Modality` trait

```rust
use sokm::{ModalInput, ModalityReport, Modality};

// Any SOKM modality (ConfiguredModality, EmotionalConfiguredModality,
// ConfiguredGestaltModality, ModalNetwork, ...) implements this trait.
fn run_one_tick(m: &mut dyn Modality, x: &[f64], t: u64) -> ModalityReport {
    let report = m.tick(x, &ModalInput { class: Some(0), event_time: t });
    for (kernel_idx, class) in &report.newly_labelled {
        println!("kernel {kernel_idx} inherited class {class}");
    }
    report
}
```

### Class taxonomy

```rust
use sokm::{ClassEntry, ClassRegistry, ModalityDescriptor, NetworkOntology};

// Build a registry — pure advisory, never in a hot path
let mut registry = ClassRegistry::default();
registry.register(1, ClassEntry { name: "facts".into(), description: None, created_tick: 0 });
registry.register(2, ClassEntry { name: "tasks".into(), description: None, created_tick: 0 });

// Reverse lookup: name → u32
assert_eq!(registry.class_for_name("facts"), Some(1));

// Next unoccupied id for a new concept
assert_eq!(registry.next_available(), Some(3));

// Readable label even for unregistered ids
assert_eq!(registry.get_or_name(99), "class_99");
```

### Modality ontology

```rust
use sokm::{ClassEntry, ClassRegistry, ModalityDescriptor, NetworkOntology};

let mut ontology = NetworkOntology::default();
ontology.add_modality(ModalityDescriptor {
    name: "audio".into(),
    domain: Some("acoustic".into()),
    ..Default::default()
});
ontology.add_modality(ModalityDescriptor {
    name: "semantic".into(),
    domain: Some("text".into()),
    ..Default::default()
});
ontology.classes_for_mut(0).register(1, ClassEntry { name: "bark".into(), description: None, created_tick: 0 });

// Human-readable activation label
assert_eq!(ontology.describe_activation(0, Some(1)), "audio/bark");
assert_eq!(ontology.describe_activation(0, None),    "audio/unlabelled");
assert_eq!(ontology.describe_activation(9, Some(1)), "unknown_9/bark");

// Reverse lookup for LLM agents
assert_eq!(ontology.modality_by_name("audio").map(|(i, _)| i), Some(0));
```

## Edge store backends

Two backends are provided. Both produce identical results — `SparseEdgeStore`
is a drop-in replacement for `HashEdgeStore` with better performance on large graphs.

| Backend | Use case |
|---------|----------|
| `HashEdgeStore` | Tests and small graphs |
| `SparseEdgeStore` | Production CSR-backed workloads |

Custom backends implement the `EdgeStore` trait. Backends that need to survive
kernel compaction (index remapping after extinct-kernel removal) must also
implement `Reindex`.

## Examples

```bash
cargo run -p sokm --example hebbian_link
```

Demonstrates decay, strengthen, prune, and soft propagation on a small graph.
Shows edge weight growth under repeated co-activation, decay when co-activation stops, and cued recall via `propagate_soft`.

```text
=== Phase 1: co-activate nodes 0 and 1 for 20 ticks ===
tick   w(0,1)       edges     
1      0.100000     1           ← edge created at w_init
5      0.273410     1
10     0.480643     1
15     0.677768     1
20     0.865280     1           ← weight approaches w_max (1.0) after 20 ticks

=== Phase 2: stop co-activating — decay only for 30 ticks ===
tick   w(0,1)       edges     
25     0.823080     1
30     0.782937     1
...
50     0.641015     1           ← edge survives: w still above min_weight (0.001)

=== Phase 3: rebuild with 3 nodes, then soft propagate ===
edges after 10 ticks: 3
soft propagation from node 0:
  node 1 → 0.393653            ← cued recall: node 1 activated via learned edge
  node 2 → 0.315803            ← weaker recall: node 2 less strongly co-activated
```

## Benchmarks

```bash
cargo bench -p sokm
```

Covers `tick`, `decay`, `strengthen`, `prune`, `propagate_soft`, and
`propagate` on a 1 000-node graph with 50 active nodes.

## Crate map

```
sokm              ← link layer + Modality trait (this crate)   [sokm-core]
sokm-kernel       ← kernel units, growth, STM                  [sokm-core]
sokm-emotion      ← per-kernel emotion variables, global state [sokm-core]
sokm-multimodal   ← cross-modal memory: GestaltKernelGraph (2-modality)
                    + ModalNetwork (N-modality)                 [sokm-core]
```

## API

### Hebbian link

| Symbol | Description |
|--------|-------------|
| `tick(store, activated, t, cfg, decay)` | Decay + strengthen + prune in one call; `decay: DecayMode` |
| `SokmReport` | `{ strengthened: usize, pruned: usize, decayed: usize }` — returned by `tick` |
| `top_n(activated, n)` | Return top-N `(K, f64)` pairs by score; allocates only the slice you need |
| `SokmConfigError` / `SokmConfigWarning` | Validation error / warning from `SokmConfig::validate()` |
| `propagate(store, fired, cfg)` | Binary propagation [Hoya Eq. 4.4] |
| `propagate_soft(store, scores, cfg)` | Graded propagation [Hoya Eq. 4.3] |
| `HashEdgeStore<N>` | HashMap-backed edge store |
| `SparseEdgeStore<N>` | CSR-backed edge store (production) |
| `EdgeStore` | Trait for custom backends |
| `SokmConfig` | `xi`, `gamma`, `delta`, `w_init`, `w_max`, `min_weight`, `p1` |

### Modality contract

| Symbol | Description |
|--------|-------------|
| `Modality` | Object-safe trait: `score`, `tick`, `compact`, `maintain`, `kernel_count`, `kernel_class` |
| `ModalInput` | `{ class: Option<u32>, event_time: u64 }` |
| `ModalityReport` | construct via `ModalityReport::new(activated, grew, newly_extinct, newly_labelled, event_time)` |
| `ModalityReport::activated` | `Vec<(usize, Option<u32>)>` — `(kernel_idx, class)` for each activated kernel |
| `ModalityReport::grew` | `bool` — new kernel grown this tick |
| `ModalityReport::newly_extinct` | `usize` — kernels that became extinct this tick |
| `ModalityReport::newly_labelled` | `Vec<(usize, u32)>` — `(kernel_idx, class)` for kernels that inherited a label this tick |
| `ModalityReport::event_time` | `u64` — echoed from `ModalInput` |

### Class taxonomy

| Symbol | Description |
|--------|-------------|
| `ClassEntry` | `{ name: String, description: Option<String>, created_tick: u64 }` |
| `ClassRegistry` | `register`, `get`, `get_or_name`, `contains`, `class_for_name`, `next_available`, `remove`, `iter`, `len`, `is_empty` |
| `ModalityDescriptor` | `{ name: String, description: Option<String>, domain: Option<String>, input_dim: Option<usize> }` |
| `NetworkOntology` | `add_modality`, `set_modality`, `modality`, `modality_count`, `iter`, `modality_by_name`, `classes_for(modal_idx)`, `classes_for_mut(modal_idx)`, `describe_activation` |
| `ClassAlignment` | directed cross-modal class equivalence table; `declare(src_modal, src_class, dst_modal, dst_class)`, `aligned(src_modal, src_class, dst_modal, dst_class) -> bool`, `iter`; consulted by `sokm-multimodal::cross_strengthen_deltas` when `require_class_match=true` |
| `ClassAlignmentKey` | `{ src_modal: usize, src_class: u32, dst_modal: usize, dst_class: u32 }` |

## Design notes

**Goal:** pure Hebbian edge mechanics with no knowledge of kernel units. The link layer is the lowest level in the crate stack.

**Why separate from `sokm-kernel`:** edge logic is generic over any node type `N: Hash + Eq + Copy`; kernel types (usize indices) must not bleed into edge arithmetic. `sokm-kernel` can be tested standalone; `sokm-multimodal` uses both independently with different edge stores.

**Two backends, not one:** `HashEdgeStore` gives predictable iteration order — useful in unit tests. `SparseEdgeStore` uses a CSR layout for cache-friendly traversal on large graphs. Both satisfy the `EdgeStore` + `Reindex` traits so callers are backend-agnostic. A single `HashMap<(N,N), f64>` was considered but rejected: poor cache behavior at scale and no path to CSR.

**`Reindex` is optional:** backends that never survive compaction (tests, ephemeral graphs) implement only `EdgeStore`. Only production backends need `Reindex`.

## MSRV

Rust 1.95 (stable). No nightly required.

## Reference

Tetsuya Hoya (2005), *Artificial Mind System: Kernel Memory Approach*, Springer.
Equations 4.1, 4.3–4.4, 4.6–4.7.

## License

MIT OR Apache-2.0
