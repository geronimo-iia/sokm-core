# Decision: KernelGraph::maintain — caller-driven lifecycle

**Date:** 2026-08-12
**Status:** Accepted

## Context

`compact()` and `merge_similar()` are structural operations that do not belong in `tick()`.
`tick()` is a hot path with predictable, bounded latency. Both structural operations are
O(n) and O(n²) respectively — they must be called explicitly between ticks, not implicitly
during ingestion.

Before B28, callers had to sequence `compact()` then `merge_similar()` manually and had no
composable way to get the composed index map needed for cross-edge reindexing (B29).

## Decision

Add `KernelGraph::maintain(cfg: &KernelConfig)` and `maintain_with_map(cfg) -> Vec<Option<usize>>`:

```rust
pub fn maintain_with_map(&mut self, cfg: &KernelConfig) -> Vec<Option<usize>>
where S: Reindex
{
    let Some(ref m) = cfg.merge_similar else { return Vec::new(); };
    let m1 = self.compact_with_map();           // M1: pre-merge compact
    let (_count, m2) = self.merge_similar_with_map(m.threshold, m.w_max); // M2: post-merge compact
    m1.iter().map(|e| e.and_then(|i| m2.get(i).copied().flatten())).collect()
}
```

The returned map composes M1∘M2: for each original index i, `map[i] = Some(j)` means i
survived both phases as j, `map[i] = None` means i was removed.

Returns empty vec when `cfg.merge_similar` is `None` — signals "no structural change" to
callers that use the map for reindexing.

`maintain()` delegates to `maintain_with_map` and discards the map — convenience method.

`MergeSimilarConfig { threshold, w_max }` added to `KernelConfig` as
`Option<MergeSimilarConfig>` with `#[serde(default)]`.

## Why compose M1∘M2 rather than a single compact

`merge_similar_with_map` internally calls `compact_with_map()` after all merges. The
pre-merge compact (M1, removing extinct kernels) and post-merge compact (M2, removing
absorbed kernels) are two independent index remappings. Cross-edge reindexers need a
single map from pre-maintenance indices to post-maintenance indices — that requires
composing both phases.

Calling `compact_with_map` again after `merge_similar` would be wrong: the graph is
already clean after M2, so a second `compact_with_map` returns an identity map, not M2.

## Consequences

- `tick()` is unchanged.
- Scheduling is the caller's responsibility (e.g. every N ticks, after training phase,
  before checkpointing).
- `maintain_with_map` is the primitive required by `Modality::maintain` (B29).
