# Plan: ConfiguredGestaltModality

## Problem

`impl Modality for GestaltKernelGraph` silently uses `GestaltConfig::default()` for
runtime params at tick time. A `GestaltKernelGraph` used through the `Modality` trait
behaves differently than one used directly — wrong decay, wrong thresholds, wrong cross
params. The `Modality` trait is supposed to hide config, not corrupt it.

## Decision

Mirror `ConfiguredModality` from `sokm-kernel`:

- Add `ConfiguredGestaltModality` in `sokm-multimodal/src/modality.rs`
- Remove `impl Modality for GestaltKernelGraph` — the direct impl is the bug
- Export `ConfiguredGestaltModality` from `lib.rs`
- Decision doc + CHANGELOG

## Tasks

### Task 1: Create `crates/sokm-multimodal/src/modality.rs`

- `ConfiguredGestaltModality<S1, S2, K1, K2>` struct with fields:
  - `pub graph: GestaltKernelGraph<S1, S2, K1, K2>`
  - `pub cfg: GestaltConfig`
- `new(edges1, edges2, dim1, dim2, cfg)` constructor
- `impl Modality` — direct delegation to `graph.tick` / `graph.recall_from` using `self.cfg`
  - `score` uses `self.graph.dim1` for the split (already owned)
  - `tick` calls `GestaltKernelGraph::tick` with `self.cfg`
  - `compact` delegates to `GestaltKernelGraph::compact` (Modality trait version)
  - `kernel_count` / `kernel_class` delegate unchanged

### Task 2: Remove `impl Modality for GestaltKernelGraph` from `graph.rs`

- Delete the entire `impl Modality for GestaltKernelGraph` block
- The direct `score`/`tick`/`compact`/`kernel_count`/`kernel_class` methods on the
  struct itself are NOT removed — they are the primary API

### Task 3: Wire up `lib.rs`

- Add `pub(crate) mod modality;`
- Add `pub use modality::ConfiguredGestaltModality;`

### Task 4: Decision doc + CHANGELOG

- Create `docs/decisions/0.4.0/configured-gestalt-modality.md`
- Add CHANGELOG entry under `[Unreleased]`

**Run after each task:**
```bash
cargo test -p sokm-multimodal 2>&1 | tail -5
cargo fmt --check
cargo clippy -- -D warnings
```
