# Design: Class Taxonomy & Modality Ontology

**Date:** 2026-08-04  
**Status:** Design — not planned  
**Depends on:** v0.4.0 (ModalNetwork complete)

## Motivation

Class labels are bare `u32` integers. An agent carries `1=facts, 2=tasks, ...` in its
system prompt as a static convention. Two failure modes:

1. Unlabelled kernels accumulate silently — label inheritance is not guaranteed.
2. Taxonomy is fixed at authoring time — new domains appear that don't fit.

The improvement doc (`sokm-rs/docs/improvements/2026-07-29-class-taxonomy-management.md`)
proposes an LLM-managed registry. Bringing the core types into `sokm-core` enables the
full stack (sokm-store SQLite, sokm-mcp tools, agent taxonomy loop) to build on a stable
foundation.

## Core insight: modality as namespace

A modality is a **namespace** for kernel indices:
- Modality 0 "audio": kernels 0..N_audio
- Modality 1 "semantic": kernels 0..N_semantic
- Kernel 3 in modality 0 ≠ kernel 3 in modality 1

Class labels are **not** scoped to a modality. The algorithm already treats them as
globally shared: `require_class_match` fires when `src_class == dst_class` across
modality boundaries. Class `42` in audio and class `42` in semantic ARE the same concept
— that's how cross-edge Hebbian binding works.

This maps directly to a lightweight ontology:

| Ontology concept | sokm-core representation |
|---|---|
| Namespace | `ModalityDescriptor` — names the kernel space |
| Term / concept | `ClassEntry` — names a shared class `u32` |
| Learned relation | Cross edge (`CrossEdgeStore`) — Hebbian, directed |
| Declared relation | Future: `ClassAlignment` table |

The cross edges ARE the learned ontological relations between modalities. The registry
gives human-readable names to concepts and namespaces so an LLM can query the structure
without reading raw `u32` integers.

## Changes in sokm-core

### Layer 1: `sokm` crate — new file `src/registry.rs`

#### `ModalityDescriptor`

Named metadata for one modality. Pure advisory — no algorithm path reads it.

```rust
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct ModalityDescriptor {
    pub name: String,
    pub description: Option<String>,
    pub domain: Option<String>,    // "audio", "text", "image", "proprioception"
    pub input_dim: Option<usize>,  // advisory, not enforced
}
```

#### `ClassEntry`

One named concept in the shared class namespace.

```rust
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub struct ClassEntry {
    pub name: String,
    pub description: Option<String>,
    pub created_tick: u64,
}
```

#### `ClassRegistry`

Global registry: class `u32` → human-readable entry. Not scoped per modality —
consistent with the algorithm's shared-class assumption.

```rust
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct ClassRegistry {
    entries: HashMap<u32, ClassEntry>,
}

impl ClassRegistry {
    pub fn register(&mut self, class: u32, entry: ClassEntry) -> Option<ClassEntry>
    pub fn get(&self, class: u32) -> Option<&ClassEntry>
    pub fn get_or_name(&self, class: u32) -> String       // name or "class_{class}"
    pub fn contains(&self, class: u32) -> bool
    pub fn class_for_name(&self, name: &str) -> Option<u32>  // reverse: name → u32
    pub fn next_available(&self) -> u32                   // max occupied id + 1, or 0
    pub fn remove(&mut self, class: u32) -> Option<ClassEntry>
    pub fn iter(&self) -> impl Iterator<Item = (u32, &ClassEntry)>
    pub fn len(&self) -> usize
    pub fn is_empty(&self) -> bool
}
```

`get_or_name` — callers never see raw u32 in output if they hold a registry.

`class_for_name` — reverse lookup: LLM knows a concept name ("bark"), needs the u32
to pass into `ModalInput::class`. Without this, the name→class direction is missing.

`next_available` — LLM taxonomy loop needs "what int should I use for a new class?"
before calling `sokm_class_define`. Returns `entries.keys().max().map(|m| m + 1).unwrap_or(0)`.
Wrapping on `u32::MAX` is the caller's problem — document this.

### Layer 2: `sokm-kernel` — `KernelTickReport::newly_labelled`

**Breaking change.** Currently `usize` (count only). Change to `Vec<(usize, u32)>`
(kernel index + inherited class):

```rust
// Before
pub newly_labelled: usize,

// After
pub newly_labelled: Vec<(usize, u32)>,
```

The label inheritance loop in `graph.rs` already has `(i, class)` — push instead of
count. Callers that wrote `.newly_labelled > 0` switch to `.newly_labelled.is_empty()`.

### Layer 3: `sokm` crate — `ModalityReport`

Add `#[non_exhaustive]` and new field. Both changes are breaking — land together:

```rust
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModalityReport {
    pub activated: Vec<(usize, Option<u32>)>,
    pub grew: bool,
    pub newly_extinct: usize,
    pub newly_labelled: Vec<(usize, u32)>,  // new
    pub event_time: u64,
}
```

All four adapters (`ConfiguredModality`, `EmotionalConfiguredModality`,
`ConfiguredGestaltModality`, `ModalNetwork`) must propagate this field.

`ConfiguredGestaltModality` wraps two sub-modalities — concatenate both
`newly_labelled` Vecs. Kernel indices within each sub-modality remain independent
(both index from 0), so the consumer needs to know which sub-modality produced
which pair. Options:

- Keep flat `Vec<(usize, u32)>` — ambiguous for GestaltModality; acceptable if
  consumer only cares about the class events, not which sub-kernel.
- Or: `Vec<(usize, Option<usize>, u32)>` where the middle field is a sub-modality
  discriminant. Overly complex for the GestaltModality edge case.

**Decision:** Flat. The `GestaltModality` case is a known ambiguity. Consumers
that need exact kernel identity must use `ModalNetwork` with two separate nodes
instead of `ConfiguredGestaltModality`.

### Layer 4: `sokm-multimodal` — `NetworkTickReport` only

`NetworkTickReport` is already `#[non_exhaustive]` — no semver issue:

```rust
pub struct NetworkTickReport {
    pub modalities: Vec<ModalityReport>,
    pub cross_strengthened: usize,
    pub cross_pruned: usize,
    pub newly_labelled: Vec<(usize, usize, u32)>,  // new: (modal_idx, kernel_idx, class)
}
```

Built in `ModalNetwork::tick` by iterating `modalities` reports and collecting
`(modal_idx, kernel_idx, class)` triples.

`NetworkOntology` lives in `sokm` — see Layer 1.

`ModalNetworkBuilder` gains `build_with_ontology()` which returns
`(ModalNetwork, NetworkOntology)`. The ontology type is imported from `sokm`.
This keeps `sokm-store` and `sokm-mcp` depending only on `sokm`, not on
`sokm-multimodal`, when they need to serialize the ontology.

### Layer 1 addendum: `NetworkOntology` in `sokm`

`NetworkOntology` has zero dependencies on `sokm-multimodal` types — it owns only
`Vec<ModalityDescriptor>` and `ClassRegistry`, both defined in `sokm`. Placing it
in `sokm-multimodal` would force `sokm-store` and `sokm-mcp` to pull in the entire
multimodal crate (gestalt graph, cross-edge machinery) just to serialize a name-and-
description map. Placing it in `sokm` keeps the dependency graph clean.

```rust
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct NetworkOntology {
    pub modalities: Vec<ModalityDescriptor>,    // index-aligned with ModalNetwork
    pub classes: ClassRegistry,
}

impl NetworkOntology {
    // Construction
    pub fn add_modality(&mut self, desc: ModalityDescriptor) -> usize  // push, return idx
    pub fn set_modality(&mut self, idx: usize, desc: ModalityDescriptor)
    pub fn modality_count(&self) -> usize

    // Forward lookup (idx → descriptor)
    pub fn modality(&self, idx: usize) -> Option<&ModalityDescriptor>
    pub fn iter(&self) -> impl Iterator<Item = (usize, &ModalityDescriptor)>  // for sokm-store

    // Reverse lookup (name → idx) — LLM thinks in names, not indices
    pub fn modality_by_name(&self, name: &str) -> Option<(usize, &ModalityDescriptor)>

    // Human-readable output
    pub fn describe_class(&self, class: u32) -> String  // delegates to ClassRegistry::get_or_name
    pub fn describe_activation(
        &self,
        modal_idx: usize,
        kernel_class: Option<u32>,   // None → "audio/unlabelled"
    ) -> String  // "audio/bark", "semantic/facts", "audio/unlabelled", "unknown_2/bark"
}
```

`describe_activation` contract for each case:
- `modal_idx` valid + `kernel_class` `Some(c)` + class registered → `"{modality_name}/{class_name}"`
- `modal_idx` valid + `kernel_class` `Some(c)` + class not registered → `"{modality_name}/class_{c}"`
- `modal_idx` valid + `kernel_class` `None` → `"{modality_name}/unlabelled"`
- `modal_idx` out of range → `"unknown_{modal_idx}/..."` — never panic

`iter()` with indices is required by sokm-store to serialize `(idx, descriptor)` pairs
to the `modality_descriptor` table. `modalities.iter().enumerate()` works but naming it
makes the contract explicit.

`modality_by_name` is the critical reverse path: LLM issues `sokm_modality_list()`,
reads `"audio"`, later wants to query `ModalNetwork::recall(audio_idx, ...)`. Without
reverse lookup it must scan the list manually.

#### `ModalNetworkBuilder` — descriptor support

```rust
builder
    .add_modality(Box::new(audio_mod))
    .with_descriptor(ModalityDescriptor {
        name: "audio".into(),
        domain: Some("acoustic".into()),
        ..Default::default()
    })
    .add_modality(Box::new(semantic_mod))
    .with_descriptor(ModalityDescriptor {
        name: "semantic".into(),
        domain: Some("text".into()),
        ..Default::default()
    })
    .restore_cross(0, 1, store)
    .build_with_ontology()  // returns (ModalNetwork, NetworkOntology)
```

Or build ontology separately — `with_descriptor` is ergonomic sugar, not required.

## What does NOT change

- `ModalInput` — unchanged
- `KernelConfig::label_inherit_threshold` — unchanged
- `CrossEdgeStore`, `cross_strengthen_deltas`, `cross_propagate_soft` — unchanged
- `ModalNetwork::tick`, `recall`, `recall_path`, `compact` — unchanged
- The Hebbian algorithm — `ClassRegistry` is advisory, never in a hot path
- `reconstruct()` deferred status — unchanged

## What sokm-rs builds on top

`sokm-rs/sokm-store`:
- `class_registry` SQLite table — stores `ClassEntry` (serde from `sokm`)
- `modality_descriptor` SQLite table — stores `ModalityDescriptor` per network

`sokm-rs/sokm-mcp`:
- `sokm_class_define(class, name, description)` — inserts into registry
- `sokm_class_registry()` — returns all entries
- `sokm_modality_list()` — returns descriptor per modality index
- `sokm_newly_labelled` events surfaced in `RememberResult` / `ObserveResult`

The LLM taxonomy management loop (load registry → inspect unlabelled → classify →
flush) is application-level logic in sokm-rs. sokm-core only provides the types
and the event surface.

## Future: `ClassAlignment`

Currently `require_class_match` uses raw `u32` equality. A future `ClassAlignment`
table would allow declaring:

```
class 42 in modality "audio" aligns with class 7 in modality "semantic"
```

This would change `cross_strengthen_deltas` to use alignment lookup instead of
equality. Not designed here — defer until cross-modal taxonomy divergence is observed
in practice.

## Sequencing

Each task is a standalone commit:

1. `ClassRegistry`, `ClassEntry`, `ModalityDescriptor`, `NetworkOntology` in `sokm` — no cascade
2. `KernelTickReport::newly_labelled` → `Vec<(usize, u32)>` in `sokm-kernel`
3. `ModalityReport` `#[non_exhaustive]` + `newly_labelled` field — cascades to all adapters
4. `NetworkTickReport::newly_labelled` + `ModalNetworkBuilder::build_with_ontology` in `sokm-multimodal`

Tasks 3 and 4 must land in that order. Tasks 1 and 2 are independent of each other
and of 3+4.

## Placement summary

| Type | Crate | Reason |
|---|---|---|
| `ClassEntry` | `sokm` | base vocabulary |
| `ClassRegistry` | `sokm` | base vocabulary |
| `ModalityDescriptor` | `sokm` | base vocabulary |
| `NetworkOntology` | `sokm` | no multimodal deps; sokm-store/sokm-mcp import sokm only |
| `KernelTickReport::newly_labelled` | `sokm-kernel` | closest to the inheritance loop |
| `ModalityReport::newly_labelled` | `sokm` | part of `Modality` contract |
| `NetworkTickReport::newly_labelled` | `sokm-multimodal` | aggregated from ModalityReports |
| `ModalNetworkBuilder::build_with_ontology` | `sokm-multimodal` | returns `(ModalNetwork, NetworkOntology)` |
