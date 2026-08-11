# Plan: GestaltKernelGraph owns dim1/dim2

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

## Problem

`GestaltKernelGraph` does not own its input dimensionality. `dim1` and `dim2` live in
`GestaltConfig` and are passed by the caller on every `tick` and `recall_from` call.

This creates two concrete defects:

**1. `Modality::tick` fabricates a throwaway config**

```rust
// current — in impl Modality for GestaltKernelGraph
fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
    let dim1 = x.len() / 2;                    // assumes equal halves — wrong
    let cfg_split = GestaltConfig {
        dim1,
        dim2: x.len() - dim1,
        ..GestaltConfig::default()              // discards all runtime params
    };
    GestaltKernelGraph::tick(self, x, input.class, input.tick, &cfg_split, DecayMode::Apply)
}
```

The `Modality` trait exists to hide config from callers. Instead it silently uses wrong
defaults and assumes `dim1 == dim2`. This is a latent correctness bug.

**2. `score()` uses `x.len() / 2` as dim1**

Same assumption — breaks silently for asymmetric modalities.

## Why dim1/dim2 are structural, not runtime

`dim1` and `dim2` define the shape of the input space — the same way the number of
dimensions of a kernel centroid is structural. A `GestaltKernelGraph` with `dim1=4`
cannot meaningfully process a tick with `dim1=2`. Changing them mid-run would corrupt
all existing kernel centroids.

By contrast, `sokm`, `kernel`, and `cross` sub-configs contain learning rates,
thresholds, and decay constants — the same category as `SokmConfig`/`KernelConfig`
in `KernelGraph::tick`. Those stay caller-side, consistent with the rest of the workspace.

## Design

Split `GestaltConfig` into two concerns:

- `dim1: usize`, `dim2: usize` move into `GestaltKernelGraph` as owned fields
- `GestaltConfig` retains `sokm`, `kernel`, `cross` — passed by caller on every tick

`GestaltKernelGraph::tick` and `recall_from` signatures lose the `cfg.dim1`/`cfg.dim2`
dependency — they use `self.dim1`/`self.dim2` instead.

`impl Modality` becomes a direct delegation with no fabricated config.

`GestaltConfig::validate()` loses `InvalidDim1`/`InvalidDim2` — dims are now validated
at construction, not at tick time.

---

## Tasks

### Task 1: Add `dim1`/`dim2` fields to `GestaltKernelGraph`

**File:** `crates/sokm-multimodal/src/graph.rs`

- [ ] Add `dim1: usize` and `dim2: usize` fields to the struct
- [ ] Update `new(edges1, edges2, cfg)` — store `cfg.dim1`, `cfg.dim2`
- [ ] Update `with_stores(...)` — same
- [ ] Update `tick` — replace `cfg.dim1`/`cfg.dim2` with `self.dim1`/`self.dim2`; assert uses `self.dim1 + self.dim2`
- [ ] Update `recall_from` — `compute_scores` already takes the full slice; no split needed there, but assert `x.len() == self.dim1` (src=0) or `x.len() == self.dim2` (src=1)
- [ ] Fix `impl Modality`:
  - `score(x)` — use `self.dim1` instead of `x.len() / 2`
  - `tick` — remove throwaway `cfg_split`, call `GestaltKernelGraph::tick` with `GestaltConfig::default()` for runtime params (caller using `Modality` trait accepts defaults), use `self.dim1`/`self.dim2`
- [ ] Update `DefaultGestaltGraph::default()` — `dim1`/`dim2` now come from constructor, not config

**Run:**
```bash
cargo test -p sokm-multimodal 2>&1 | tail -5
```

---

### Task 2: Remove `dim1`/`dim2` from `GestaltConfig`

**File:** `crates/sokm-multimodal/src/config.rs`

- [ ] Remove `dim1` and `dim2` fields from `GestaltConfig`
- [ ] Remove `#[allow(clippy::derivable_impls)]` — `Default` is now derivable
- [ ] Replace manual `Default` impl with `#[derive(Default)]`
- [ ] Remove `InvalidDim1` and `InvalidDim2` variants from `CrossConfigError`
- [ ] Remove dim checks from `GestaltConfig::validate()`
- [ ] Update tests that set `dim1`/`dim2` on `GestaltConfig` — remove those fields

**Run:**
```bash
cargo test -p sokm-multimodal 2>&1 | tail -5
```

---

### Task 3: Update all call sites

**Files:** tests in `graph.rs`, `examples/`, `benches/gestalt.rs`, `src/lib.rs` doctest

All `GestaltConfig { dim1: N, dim2: N, ..GestaltConfig::default() }` constructions
become plain `GestaltConfig::default()` (or `GestaltConfig { cross: ..., ..Default::default() }`).

`GestaltKernelGraph::new(e1, e2, &cfg)` gains `dim1` and `dim2` — update all
construction sites to pass them explicitly:
```rust
// before
GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), &GestaltConfig { dim1: 2, dim2: 2, ..Default::default() })

// after
GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), 2, 2, &GestaltConfig::default())
```

- [ ] Update all tests in `graph.rs`
- [ ] Update `src/lib.rs` doctest
- [ ] Update `examples/convergence.rs`, `examples/compact_lifecycle.rs`, `examples/kernel_count.rs`
- [ ] Update `benches/gestalt.rs`

**Run:**
```bash
cargo test -p sokm-multimodal
cargo build -p sokm-multimodal --examples --benches
```

---

### Task 4: Decision doc + CHANGELOG

**Files:**
- Create: `docs/decisions/0.4.0/gestalt-owned-dims.md`
- Modify: `CHANGELOG.md`

- [ ] Write decision doc — problem (fabricated config in `Modality::tick`), why dims are
  structural, why runtime params stay caller-side, analogy to `KernelGraph::tick`
- [ ] Add CHANGELOG entry under `[Unreleased]`:
  - `GestaltKernelGraph` now owns `dim1`/`dim2` — passed at construction, not per-tick
  - `GestaltConfig` no longer contains `dim1`/`dim2` — breaking change
  - `impl Modality for GestaltKernelGraph` no longer fabricates a throwaway config

**Run:**
```bash
cargo test --workspace 2>&1 | tail -5
cargo fmt --check
cargo clippy -- -D warnings
```
