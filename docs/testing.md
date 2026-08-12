# Testing Guide

## Running tests

```bash
cargo test --workspace                              # full suite (147 tests post-Wave-3, 2 ignored)
cargo test -p sokm                                  # link layer only
cargo test -p sokm-kernel                           # kernel layer only
cargo test -p sokm-emotion                          # emotion layer only
cargo test -p sokm-multimodal                       # multimodal layer only
cargo test --workspace --features sokm-kernel/simd  # with SIMD scoring path
```

## Suite layout

11 test suites across 4 crates:

| Crate | Suites | What is covered |
|-------|--------|----------------|
| `sokm` | `ops`, `sparse`, `config`, `registry` | decay/strengthen/prune, SparseEdgeStore CSR+pending, SokmConfig validation, ClassRegistry |
| `sokm-kernel` | `graph`, `store`, `config`, `stm` | KernelGraph tick loop, DefaultKernelStore, KernelConfig, STM eviction |
| `sokm-emotion` | `graph`, `config` | EmotionalKernelGraph tick, EmotionStore alignment, EmotionConfig |
| `sokm-multimodal` | `graph`, `cross`, `network` | GestaltKernelGraph, CrossEdgeStore, ModalNetwork |

Tests live in `#[cfg(test)] mod tests` blocks at the bottom of each source file. No separate `tests/` directory.

## Doctests

4 doctest suites (one per crate). Two are marked `rust,ignore`:
- `sokm-multimodal/src/graph.rs` — requires pre-built graph state, would need full setup
- `sokm-multimodal/src/network.rs` — builder example too long for inline doctest

Doctests run automatically with `cargo test --workspace`.

## Test categories

**Unit** — pure function inputs/outputs: activation scoring, decay formula, prune threshold boundary. Most tests in `sokm` and `sokm-kernel` are unit tests.

**Integration** — multi-tick sequences: kernel growth and extinction across ticks, cross-edge formation and decay, compact/reindex roundtrip, label inheritance. Most tests in `sokm-multimodal` are integration tests.

**Regression** — pin specific bugs:
- `touch_does_not_decrease_last_activated` — high-water mark fix (B10)
- `backward_time_does_not_extinguish_live_kernel` — non-monotonic tick safety
- `compact_reindexes_cross_edges` — identity map for unchanged modality side (B11)
- `csr_and_pending_are_disjoint` — CSR+pending exclusivity invariant (B6)

## Ignored tests (2)

The 2 ignored tests are doctests marked `rust,ignore` — they compile but do not run (would need external state). They are not skipped for correctness reasons.

## Maintenance lifecycle tests

Tests for `maintain()` / `merge_similar()` / `MergeSimilarConfig` follow the same
`#[cfg(test)]` pattern. Key assertions:

- `merge_similar` reduces kernel count when centroids are within threshold
- `maintain_with_map` returns a composed map that correctly remaps external indices
- `EmotionStore` remains length-aligned after `EmotionalKernelGraph::maintain()`
- `ModalNetwork::maintain()` reindexes cross edges; no stale indices after the call

## Bench

```bash
cargo bench -p sokm-kernel                          # kernel activation bench
cargo bench -p sokm-kernel --features simd          # SIMD path
cargo bench -p sokm-multimodal                      # gestalt_tick, recall_from
cargo bench --workspace --no-run                    # compile-check all benches
```

Bench results snapshot: `docs/benchmarks.md` (Wave 2 baseline 2026-08-11; Wave 3 results 2026-08-12).
