# Decision: Class Taxonomy & Modality Ontology

**Version:** 0.4.0  
**Date:** 2026-08-04

## Decision

Add `ClassEntry`, `ClassRegistry`, `ModalityDescriptor`, and `NetworkOntology` to the `sokm`
crate. Add `newly_labelled: Vec<(usize, u32)>` to `KernelTickReport` and `ModalityReport`.
Add `newly_labelled: Vec<(usize, usize, u32)>` to `NetworkTickReport`. Add
`ModalNetworkBuilder::with_descriptor` and `build_with_ontology`.

## Context

Class labels were bare `u32` integers. An agent carried a static mapping (`1=facts, 2=tasks`)
in its system prompt with no machine-readable representation in the core library. Two failure
modes motivated this feature:

1. Unlabelled kernels accumulated silently — the `newly_labelled` event surface was count-only,
   so the upper stack could not identify which kernels were newly labelled or what class they
   inherited.
2. Taxonomy was fixed at authoring time — no API to register new classes, look up a name→id
   reverse mapping, or query "what integer should I use for a new concept?"

The improvement doc `sokm-rs/docs/improvements/2026-07-29-class-taxonomy-management.md` proposed
an LLM-managed registry. Bringing the core types into `sokm-core` enables the full stack
(`sokm-store` SQLite, `sokm-mcp` tools, agent taxonomy loop) to build on a stable foundation.

## Core insight: modality as namespace, classes as global

A modality is a **namespace** for kernel indices. Modality 0 "audio" owns kernels `0..N_audio`;
modality 1 "semantic" owns kernels `0..N_semantic`. Kernel 3 in modality 0 ≠ kernel 3 in
modality 1.

Class labels are **not** scoped to a modality. This is proven by `require_class_match` in
`cross_strengthen_deltas`: it fires when `src_class == dst_class` across modality boundaries.
Class `42` in audio and class `42` in semantic ARE the same concept — that is how cross-edge
Hebbian binding works.

This maps to a lightweight ontology:

| Ontology concept | sokm-core representation |
|---|---|
| Namespace | `ModalityDescriptor` — names the kernel space |
| Term / concept | `ClassEntry` — names a shared class `u32` |
| Learned relation | Cross edge — Hebbian, directed |
| Declared relation | Future: `ClassAlignment` table |

## Placement: all new types in `sokm`

`NetworkOntology` has zero dependencies on `sokm-multimodal` types — it owns only
`Vec<ModalityDescriptor>` and `ClassRegistry`. Placing it in `sokm-multimodal` would force
`sokm-store` and `sokm-mcp` to pull in the entire multimodal crate (gestalt graph, cross-edge
machinery) just to serialize a name-and-description map. Placing it in `sokm` keeps the
dependency graph clean and allows any layer of the stack to reference class/ontology types
without pulling in upper crates.

## Breaking changes

**`KernelTickReport::newly_labelled`**: changed from `usize` (count) to `Vec<(usize, u32)>`
(kernel index + class pairs). The label inheritance loop in `graph.rs` already had the pair
available; the change is push-vs-increment.

**`ModalityReport`**: gained `#[non_exhaustive]` + `newly_labelled: Vec<(usize, u32)>`. Both
land in the same commit. `#[non_exhaustive]` prevents downstream struct literal construction —
the implementation deviation (see below) enforced this correctly.

## Implementation deviation from plan

The plan used direct struct literals (`ModalityReport { ... }`) in adapter crates. `#[non_exhaustive]`
forbids struct literal construction outside the defining crate (E0639). Resolution: added
`ModalityReport::new(...)` constructor in `sokm/src/modality.rs`. All adapter impls call it.
This is strictly better — `#[non_exhaustive]` now actually protects downstream crates as intended,
and the constructor centralises field defaults when new fields are added.

## `ModalityReport::new` vs public fields

`ModalityReport` fields remain `pub` — callers that read fields are unaffected. The constructor
is required only for crates outside `sokm` that create the struct. Internal `sokm` code may
still use struct literal syntax.

## `NetworkOntology` re-export from `sokm-multimodal`

`NetworkOntology` is re-exported from `sokm-multimodal/src/lib.rs` for convenience — callers
who import `sokm-multimodal` to use `ModalNetworkBuilder` can import `NetworkOntology` from the
same crate without adding an explicit `sokm` dependency.

## Advisory contract

`ClassRegistry` and `NetworkOntology` are purely advisory. No algorithm path reads them at tick
time. They are side-channel data for LLM agents and serialization backends. This guarantees:

- Zero performance impact on `tick`, `score`, or `compact` paths.
- No invariant on registry completeness — a kernel can hold a class id with no registered entry.
- Safe to construct, serialize, or modify between ticks without locking.

## Consequences

- `sokm` exports five new types: `ClassEntry`, `ClassRegistry`, `ModalityDescriptor`,
  `NetworkOntology`, and `ModalityReport::new` constructor.
- `sokm-kernel` `KernelTickReport::newly_labelled` is a breaking change for callers that checked
  the count (e.g. `> 0`); they must switch to `.is_empty()`.
- `sokm-multimodal` `ModalNetworkBuilder` gains two new methods; `build()` is unchanged.
- `NetworkTickReport::newly_labelled` added under `#[non_exhaustive]` — no semver break.
- Upper stack (`sokm-store`, `sokm-mcp`) depends only on `sokm` for taxonomy/ontology types.
