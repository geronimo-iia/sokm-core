# Class Taxonomy & Modality Ontology

How SOKM names concepts and modalities — and why it matters for LLM agents and persistent stores.

## The problem with bare integers

SOKM kernels carry a class label `η ∈ u32`. The algorithm treats this as an opaque integer:
class `1` in modality "audio" and class `1` in modality "semantic" are the **same concept**
— `require_class_match` fires on raw equality across modality boundaries.

This works at the algorithm level. It does not work at the agent level. An LLM managing a
running SOKM system needs to:

- Assign a meaningful name when it defines a new class ("bark", "facts", "task-critical").
- Look up which integer corresponds to a known name ("what is the id for 'bark'?").
- Query which kernels were self-organised into a class without human supervision.
- Report recall results in human-readable form ("audio/bark activated at 0.89").

Without a registry, every agent conversation must carry a static mapping in the system prompt.
That mapping diverges from reality as soon as the topology changes. The registry solves this.

## Core insight: modality as namespace

A modality is a **namespace** for kernel indices:

- Modality 0 "audio": kernels `0..N_audio`
- Modality 1 "semantic": kernels `0..N_semantic`
- Kernel 3 in "audio" ≠ kernel 3 in "semantic"

Class labels are **global** across modalities — they are not scoped. Class `42` in audio IS
class `42` in semantic. Cross-edge Hebbian binding relies on this.

## The four types

### `ClassEntry` and `ClassRegistry`

`ClassEntry` is one named concept:

```rust
pub struct ClassEntry {
    pub name: String,                 // "bark"
    pub description: Option<String>, // "short impulsive percussive sound"
    pub created_tick: u64,            // tick at which this class was first defined
}
```

`ClassRegistry` maps `u32 → ClassEntry`. It is purely advisory — no algorithm path reads it.

```rust
let mut registry = ClassRegistry::default();
registry.register(1, ClassEntry { name: "bark".into(), description: None, created_tick: 0 });

// Forward: id → name
assert_eq!(registry.get(1).unwrap().name, "bark");
assert_eq!(registry.get_or_name(99), "class_99"); // fallback for unregistered ids

// Reverse: name → id (needed by LLM agents)
assert_eq!(registry.class_for_name("bark"), Some(1));

// Allocate a fresh id for a new concept — returns None if max_id == u32::MAX
let next = registry.next_available(); // Some(max_id + 1), or Some(0) if empty, or None at saturation
```

`next_available()` returns `None` when `max_id == u32::MAX` — guard if your registry is large.

### `ModalityDescriptor`

Named metadata for one modality namespace. Also purely advisory.

```rust
pub struct ModalityDescriptor {
    pub name: String,               // "audio"
    pub description: Option<String>,
    pub domain: Option<String>,     // "acoustic", "text", "image", "proprioception"
    pub input_dim: Option<usize>,   // advisory, not enforced by the algorithm
}
```

### `NetworkOntology`

Index-aligned registry for a `ModalNetwork`. Holds one `ModalityDescriptor` per registered
modality (by position) and one `ClassRegistry` **per modality** (private `Vec<ClassRegistry>`).
`describe_class` has been removed — use `classes_for(modal_idx)` to access a modality's registry.

```rust
let mut ontology = NetworkOntology::default();
let audio_idx = ontology.add_modality(ModalityDescriptor {
    name: "audio".into(),
    domain: Some("acoustic".into()),
    ..Default::default()
});
let sem_idx = ontology.add_modality(ModalityDescriptor {
    name: "semantic".into(),
    ..Default::default()
});

// Per-modality class registry — access via classes_for / classes_for_mut
ontology.classes_for_mut(audio_idx).register(1, ClassEntry { name: "bark".into(), description: None, created_tick: 0 });
ontology.classes_for_mut(sem_idx).register(1, ClassEntry { name: "topic".into(), description: None, created_tick: 0 });

// Human-readable output (looks up in the modality's own ClassRegistry)
ontology.describe_activation(audio_idx, Some(1));   // "audio/bark"
ontology.describe_activation(audio_idx, None);      // "audio/unlabelled"
ontology.describe_activation(99, Some(1));           // "unknown_99/bark"  ← never panics

// Reverse lookup for LLM agents
ontology.modality_by_name("audio")  // Some((0, &descriptor))
```

## Building a network with ontology

Use `ModalNetworkBuilder::with_descriptor` to attach descriptors as you add modalities,
then call `build_with_ontology()` to receive both the network and its ontology in one step:

```rust
use sokm::{HashEdgeStore, ModalityDescriptor};
use sokm_kernel::ConfiguredModality;
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetworkBuilder};

let cfg = GestaltConfig::default();

let (mut net, ontology) = ModalNetworkBuilder::new(CrossSokmConfig::default())
    .add_modality(Box::new(ConfiguredModality::new(
        HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())))
    .with_descriptor(ModalityDescriptor { name: "audio".into(), ..Default::default() })
    .add_modality(Box::new(ConfiguredModality::new(
        HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())))
    .with_descriptor(ModalityDescriptor { name: "semantic".into(), ..Default::default() })
    .build_with_ontology()
    .unwrap();
```

`build()` is still available if you don't need the ontology.

## The `newly_labelled` event surface

Class inheritance happens automatically when an unlabelled kernel co-activates with a labelled
neighbour above `label_inherit_threshold`. Before v0.4.0, only the count was reported.

From v0.4.0, three levels of the stack report `(kernel_idx, class)` pairs:

| Type | Field | Meaning |
|---|---|---|
| `KernelTickReport` | `newly_labelled: Vec<(usize, u32)>` | which kernels just inherited a class, within this kernel graph |
| `ModalityReport` | `newly_labelled: Vec<(usize, u32)>` | same, aggregated at modality level |
| `NetworkTickReport` | `newly_labelled: Vec<(usize, usize, u32)>` | `(modal_idx, kernel_idx, class)` across the whole network |

Typical use after a tick:

```rust
let report = net.tick(&inputs_slice, &modal_inputs);
for (modal_idx, kernel_idx, class) in &report.newly_labelled {
    let label = ontology.describe_activation(*modal_idx, Some(*class));
    println!("kernel {kernel_idx} self-organised into {label}");
}
```

## LLM taxonomy management loop

The intended agent-side workflow, built on top of `sokm-store` and `sokm-mcp`:

```
1. sokm_class_registry()          — load all known class entries
2. sokm_newly_labelled()          — list kernel/class events since last flush
3. LLM inspects unlabelled ids    — decides on names for self-organised classes
4. sokm_class_define(id, name)    — register the name
5. sokm_flush()                   — persist
```

For multi-modality ontology:

```
1. sokm_modality_list()           — list modality descriptors by index
2. LLM cross-references classes   — identifies cross-modal semantic overlap
3. sokm_class_define() as needed  — extend taxonomy
```

sokm-core provides the types and event surface. The management loop is application-level logic
in `sokm-rs`. No algorithm path is aware of the registry.

## Serialization

`ClassRegistry`, `ClassEntry`, `ModalityDescriptor`, and `NetworkOntology` all support
`serde` under the `serde` feature of the `sokm` crate:

```toml
sokm = { version = "0.4", features = ["serde"] }
```

`NetworkOntology` is designed to serialize independently of `ModalNetwork` (which is not
`Serialize` due to `Box<dyn Modality>`). Store them separately and pair by index at load time.

## What does NOT change

- `ModalInput::class` — unchanged; still `Option<u32>`, still flows into the algorithm as-is
- `require_class_match` — unchanged; still raw `u32` equality
- `CrossEdgeStore` — unchanged
- Kernel centroid or bandwidth computation — unchanged
- `ClassRegistry` contents are never read by any hot path

## `ClassAlignment` — cross-modal class equivalences

`require_class_match` uses raw `u32` equality by default. If two independently-labelled
modalities diverge in their numbering (`audio:1=dog`, `semantic:1=vehicle`), cross edges
will bind the wrong concepts.

`ClassAlignment` solves this: declare directed equivalences so `cross_strengthen_deltas`
consults the table when `require_class_match=true`. See `docs/cross-modal.md` for the
full API and `docs/decisions/0.4.0/class-alignment.md` for the design rationale.
