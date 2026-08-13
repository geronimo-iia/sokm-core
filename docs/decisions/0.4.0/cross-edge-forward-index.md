# Decision: CrossEdgeStore forward index and iterator-returning targets/sources

**Date:** 2026-08-11
**Status:** Accepted

## Context

`cross_propagate_soft` called `targets(src)` on every tick. Previously, `targets()` returned
`Vec<(usize, f64)>` — a new allocation per call. Profiling showed `Vec::from_iter` accounting
for 49% of sample time in `cross_propagate_soft` at 10k edges.

Root cause: `CrossEdgeStore` stored edges as `HashMap<(usize,usize),(f64,u64)>` with no
forward index. Every `targets(src)` call scanned the full map and collected matching entries.

## Decision

Add a forward index `fwd: HashMap<usize, Vec<usize>>` to `CrossEdgeStore`, mapping each source
kernel index to its list of destination indices. Maintain it in `strengthen`, `prune_inactive`,
`scale_all`, and `compact` (the four mutation points).

Change `targets(src) -> Vec<(usize, f64)>` to `targets(src) -> impl Iterator<Item=(usize,f64)>`.
Same for `sources(dst)` using the existing reverse index.

Zero Vec allocation at call site; the iterator walks the index entry directly.

## Alternatives considered

- **CSR (compressed sparse row)** — optimal for static graphs; requires rebuild on every
  strengthen/prune, which happens on every tick. HashMap index is O(1) amortised for dynamic
  graphs.
- **Keep Vec return, pre-allocate** — caller-side scratch buffer is possible but pushes
  allocation management to every call site.

## Consequences

- `targets()` / `sources()` signatures change to `impl Iterator` — call sites that collected
  into Vec must adapt (all internal call sites updated).
- `strengthen` / `prune_inactive` / `scale_all` / `compact` maintain the forward index.
- 54× speedup on `cross_propagate_soft` benchmark at 10k edges.
- Memory overhead: one `HashMap<usize, Vec<usize>>` entry per active source kernel.
