# Decision: GestaltKernelGraph field encapsulation

**Date:** 2026-08-06
**Status:** Proposed — see plan `2026-08-06-gestalt-field-encapsulation.md`

## Context

`GestaltKernelGraph` exposes five fields as `pub`:

```rust
pub modal1: KernelGraph<S1, K1>,
pub modal2: KernelGraph<S2, K2>,
pub cross: CrossEdgeStore,
pub dim1: usize,
pub dim2: usize,
```

Two invariant violations are silently possible today:

**1. `cross` bypass.** `cross.set(i, j, w)` called directly creates an edge at an
arbitrary weight — not `w_init` — and with no tick entry. `prune_inactive` will
prune it on the next tick. There is no compile-time or runtime guard.

**2. `modal1.compact()` without reindex.** Calling `modal1.compact_with_map()`
directly without calling `cross.reindex(&map1, &map2)` afterwards silently leaves
`cross` with stale kernel indices. No error is raised; cross-modal recall returns
wrong results.

`sokm-multimodal` is a library crate. These fields are semver surface. Fixing them
later requires a breaking change.

## Decision

**`modal1`, `modal2`, `cross` → `pub(crate)`**, with read-only `&self` accessors:

```rust
pub fn modal1(&self) -> &KernelGraph<S1, K1>
pub fn modal2(&self) -> &KernelGraph<S2, K2>
pub fn cross_edges(&self) -> &CrossEdgeStore
```

No `&mut` accessors. All mutation goes through `tick()` and `compact()`.

**`dim1`, `dim2` stay `pub`.** Structural — they define the input split, no
behavioral invariant.

**Add `compact_with_map`** to `GestaltKernelGraph`:

```rust
pub fn compact_with_map(&mut self) -> (Vec<Option<usize>>, Vec<Option<usize>>)
where
    S1: Reindex,
    S2: Reindex,
```

Returns `(map1, map2)` — the index remappings for both modalities. This is the
only correct compact path: runs `modal1.compact_with_map()`, `modal2.compact_with_map()`,
then `cross.reindex(&map1, &map2)` atomically. The existing `compact()` delegates
to it. `ConfiguredGestaltModality::compact` in `modality.rs` also delegates to it
instead of reimplementing the sequence.

**Tests: `#[cfg(test)]` escape hatch.** Three test sites call `g.cross.set(i, j, w)`
directly to establish cross edges without running a full tick sequence. These get
a private test accessor:

```rust
#[cfg(test)]
pub(crate) fn set_cross_edge_for_test(&mut self, i: usize, j: usize, w: f64)
```

Name signals test-only intent; not part of any public API.

## Alternatives Rejected

**`&mut` accessors for `modal1`/`modal2`/`cross`** — gives callers the same
bypass power as `pub` fields. Closes nothing.

**Rewrite all tests through `tick()`** — establishing known cross-edge state via
tick requires carefully staged inputs and multiple ticks; makes compact/pruning
tests brittle and harder to read. The `#[cfg(test)]` accessor is the right tool.

**Leave `cross: pub` but document the invariant** — documentation doesn't prevent
misuse across crate boundaries. The invariant must be structural.

## Consequences

- Callers doing `g.modal1.kernel_count()` migrate to `g.modal1().kernel_count()`
  — mechanical, compile-guided
- Callers doing `g.cross.edge_count()` migrate to `g.cross_edge_count()` (already
  exists) or `g.cross_edges().edge_count()`
- `compact_with_map` eliminates the duplicated sequence in `ConfiguredGestaltModality::compact`
- Semver-breaking: removing `pub` on three fields requires a minor or major bump
