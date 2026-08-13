# Decision: Modality::maintain and ModalNetwork::maintain

**Date:** 2026-08-12
**Status:** Accepted

## Context

`ModalNetwork::compact(idx)` drives structural compaction on a single modality and
reindexes all cross edges touching it. The same contract is needed for the full
maintain pass (compact + merge).

`Modality::compact()` already returns `Vec<Option<usize>>` for cross-edge reindexing.
`maintain()` follows the same contract — returns the index map so `ModalNetwork::maintain()`
can reindex all cross edges in one pass.

## Decision

Add `Modality::maintain(&mut self) -> Vec<Option<usize>>` to the trait in `sokm`.

Return contract:
- Returns empty vec when no structural change occurred (`merge_similar` is `None`).
- Returns composed M1∘M2 map when maintain fires.

Implementors:
- `ConfiguredModality` — delegates to `self.graph.maintain_with_map(&self.kernel_cfg)`
- `EmotionalKernelGraph` — delegates to `self.graph.maintain_with_map(&self.cfg.kernel)`
- `EmotionalConfiguredModality` — delegates to `self.graph.graph.maintain_with_map(&self.graph.cfg.kernel)`
- `ConfiguredGestaltModality` — calls `GestaltKernelGraph::maintain_with_map` returning `(map1, map2)`;
  builds flat map with modal2 indices offset by post-maintain `n1`

`ModalNetwork::maintain()`:

```rust
pub fn maintain(&mut self) {
    let mut maps: Vec<Vec<Option<usize>>> = self.modalities.iter()
        .map(|m| (0..m.kernel_count()).map(Some).collect())
        .collect();
    for (i, modality) in self.modalities.iter_mut().enumerate() {
        let map = modality.maintain();
        if !map.is_empty() { maps[i] = map; }
    }
    for (&(src, dst), cross) in self.cross.iter_mut() {
        cross.reindex(&maps[src], &maps[dst]);
    }
}
```

Identity maps are pre-populated for modalities that return empty vec (no structural change),
so cross edges are reindexed correctly regardless of which modalities changed.

## Object safety

`maintain` takes `&mut self` and returns `Vec<Option<usize>>` — concrete type, no generics.
Trait remains object-safe. `ModalNetwork` stores `Box<dyn Modality>`.

## Alternatives considered

- **Separate `compact_and_merge` method** — same semantics, different name. `maintain`
  matches the lifecycle terminology used in `KernelGraph` and the caller-driven design rationale.
- **`ModalNetwork` calls `compact(idx)` then `merge_similar` directly** — would require
  `ModalNetwork` to know about `KernelConfig` internals. Trait abstraction is the correct boundary.

## Consequences

- All four `Modality` implementors gain `maintain()`.
- `ModalNetwork::maintain()` is the single entry point for cross-network maintenance.
- Cross-edge indices are guaranteed consistent after `maintain()` — subsequent `tick()` calls
  will not panic on stale indices.
- `tick()` and `compact(idx)` unchanged.
