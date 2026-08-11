# Testing Guide

## Running tests

```bash
cargo test --workspace                              # full suite (448 tests, 2 ignored)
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

## Pending (Wave 2 — not yet implemented)

| ID | Item |
|----|------|
| B12 | `SparseEdgeStore::compact` with pending-not-empty |
| B13 | Property-based tests (`proptest`) |
| B14 | Isolated op bench harness (criterion + samply) |

See `docs/improvements/test-coverage-gaps.md` for detail.

## Bench

```bash
cargo bench -p sokm-kernel                          # kernel activation bench
cargo bench -p sokm-kernel --features simd          # SIMD path
cargo bench -p sokm-multimodal                      # gestalt_tick, recall_from
cargo bench --workspace --no-run                    # compile-check all benches
```

Bench results snapshot: `docs/benchmarks.md` (2026-07-30, branch `feat/multimodal`).
