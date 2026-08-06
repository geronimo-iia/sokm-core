# Class Alignment

## Status

**Proposed.** No plan yet. Depends on class taxonomy & ontology feature (planned).

## Problem

`require_class_match` in `cross_strengthen_deltas` uses raw `u32` equality to decide
whether two co-activated kernels (one per modality) should form a cross edge. This
assumes class labels are globally shared — class `42` in modality "audio" and class `42`
in modality "semantic" are the same concept.

This assumption holds when a single agent assigns all class labels from a shared taxonomy
(`ClassRegistry`). It breaks in two real scenarios:

**1. Independently labelled modalities.**
Two modalities are trained by different processes, or at different times, and their
class numbering diverges. Audio assigns `1=dog-bark`, `2=engine`. Semantic assigns
`1=vehicle`, `2=animal`. Co-activation of audio kernel class `1` and semantic kernel
class `1` produces a spurious cross edge between unrelated concepts.

**2. Taxonomy reorganisation.**
A `sokm_reclassify` bulk operation renumbers classes in one modality. Cross-edge
strengthen continues using the old equality, silently binding wrong pairs until all
existing cross edges decay.

## Proposed feature

A `ClassAlignment` table that declares explicit equivalences between class ids across
modalities. `cross_strengthen_deltas` consults the alignment when `require_class_match`
is enabled: two kernels are "same class" if their class ids are either equal OR declared
equivalent in the alignment table.

### Data model

```
class_alignment(src_modal, src_class, dst_modal, dst_class)
```

Rows are directed: `(audio, 1, semantic, 2)` means "audio class 1 aligns with semantic
class 2". Bidirectional alignment requires two rows.

In `sokm-core` terms:

```rust
pub struct ClassAlignmentKey {
    pub src_modal: usize,
    pub src_class: u32,
    pub dst_modal: usize,
    pub dst_class: u32,
}

pub struct ClassAlignment {
    pairs: HashSet<ClassAlignmentKey>,
}

impl ClassAlignment {
    pub fn declare(&mut self, src_modal: usize, src_class: u32, dst_modal: usize, dst_class: u32)
    pub fn aligned(&self, src_modal: usize, src_class: u32, dst_modal: usize, dst_class: u32) -> bool
}
```

`ClassAlignment` is advisory like `ClassRegistry` — pure lookup, no algorithm state.

### Integration point

`cross_strengthen_deltas` currently takes `&CrossSokmConfig`. The config would gain an
optional `alignment: Option<&ClassAlignment>`. When present, the same-class check becomes:

```
src_class == dst_class  OR  alignment.aligned(src_modal, src_class, dst_modal, dst_class)
```

Raw equality remains the fast path (no alignment lookup when ids already match).

`ModalNetwork::tick` passes `src` and `dst` indices to `cross_strengthen_deltas` — those
indices are already available at the call site.

### LLM management loop

Same pattern as `ClassRegistry`:

```
1. sokm_class_alignment()     — load current alignment table
2. sokm_class_registry()      — load taxonomy for both modalities
3. LLM compares class names across modalities, identifies equivalences
4. sokm_class_align(src_modal, src_class, dst_modal, dst_class)
5. sokm_flush()
```

### Where this lives

| Type | Crate |
|---|---|
| `ClassAlignment`, `ClassAlignmentKey` | `sokm` (alongside `ClassRegistry`) |
| `cross_strengthen_deltas` alignment param | `sokm-multimodal` |
| SQLite `class_alignment` table | `sokm-store` |
| MCP tools | `sokm-mcp` |

## What does NOT change

- `require_class_match = false` path — alignment is irrelevant when all pairs strengthen.
- `CrossEdgeStore` — unchanged.
- `ClassRegistry` — unchanged; alignment is a separate table, not a field on `ClassEntry`.

## Dependency

Requires `ClassRegistry` and `NetworkOntology` to be in place (class taxonomy & ontology
feature). Modality indices (`src_modal`, `dst_modal`) require `ModalNetwork` — done (v0.4.0).

## Notes

Alignment is symmetric in intent but asymmetric in storage — two rows for bidirectional.
This mirrors the directed cross-edge model: `connect(a, b)` and `connect(b, a)` are
separate. Callers wanting symmetric alignment call `declare` twice.

The `sokm_reclassify` tool (bulk episode reclassification, noted as a follow-on in the
taxonomy improvement doc) interacts with alignment: after renumbering, alignment entries
referencing the old class id become stale. Either cascade-update or require the caller to
re-declare alignment after reclassify. Not resolved here — defer to design.
