# Decision: Per-modality ClassRegistry in NetworkOntology

**Date:** 2026-08-12
**Status:** Accepted

## Context

`NetworkOntology` held a single global `ClassRegistry` as a public field:

```rust
pub classes: ClassRegistry,
```

Class IDs are assigned per-modality in practice — "class 1" in an audio modality means
something entirely different from "class 1" in a semantic modality. A global registry
conflates these namespaces. `ClassAlignment` (B21) maps
`(modal_idx, class_id) → (modal_idx, class_id)` — this requires per-modality namespaces
to be meaningful.

## Decision

Replace `pub classes: ClassRegistry` with `classes: Vec<ClassRegistry>` (private field).
Expose access via:

```rust
pub fn classes_for(&self, modal_idx: usize) -> &ClassRegistry
pub fn classes_for_mut(&mut self, modal_idx: usize) -> &mut ClassRegistry
```

`add_modality` and `set_modality` maintain `classes` in lockstep with `modalities` —
every modality slot has exactly one registry, gap-filled with `ClassRegistry::default()`.

`classes_for` out-of-range returns a static empty fallback via `OnceLock` — no panic,
same contract as `describe_activation` for unknown modality indices.

`describe_class(class)` removed — ambiguous without a modality index. Callers use
`classes_for(modal_idx).get_or_name(class)` directly.

## Alternatives considered

- **Keep global registry, add modality prefix to class names** — hides the namespace
  problem rather than solving it; `ClassAlignment` would still need per-modality lookups.
- **`HashMap<usize, ClassRegistry>`** — sparse, but modality indices are dense and
  contiguous; `Vec` with gap-fill is simpler and O(1).

## Consequences

- `NetworkOntology.classes` public field removed (breaking for direct field access).
- Serde format: `classes` shape changes from map to array — no fixtures or deserialization
  call sites existed at time of change; format break has zero impact.
- `describe_class` removed from public API.
- `ClassAlignment` (B21) can map across per-modality namespaces without ambiguity.
