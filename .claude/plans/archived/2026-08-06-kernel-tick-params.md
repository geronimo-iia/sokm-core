# KernelGraph::tick Parameter Grouping

> **For agentic workers:** Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Replace `KernelGraph::tick`'s 4 trailing config parameters with a `KernelTickParams` struct, eliminate the redundant `compute_scores` calls in `GestaltKernelGraph::tick`, and migrate all call sites in one compiler-guided pass.

**Architecture:** Change `KernelGraph::tick` signature in place (no interim name). Introduce `KernelTickParams<'a>` in `sokm-kernel`. All callers updated in the same commit — the compiler enumerates them. `GestaltKernelGraph::tick` drops its redundant `compute_scores` calls and uses `r1.scores`/`r2.scores` from the sub-tick reports.

**Branch:** `refactor/kernel-tick-params`

---

## File Map

| File | Change |
|------|--------|
| `crates/sokm-kernel/src/graph.rs` | Add `KernelTickParams`, change `tick` signature, update all internal test call sites |
| `crates/sokm-kernel/src/lib.rs` | Re-export `KernelTickParams` |
| `crates/sokm-kernel/src/modality.rs` | `ConfiguredModality::tick` — build params from `self`, call new `tick` |
| `crates/sokm-multimodal/src/graph.rs` | `GestaltKernelGraph::tick` — build params from `cfg`, call new `tick`, drop redundant `compute_scores` |
| `crates/sokm-multimodal/src/modality.rs` | `ConfiguredGestaltModality::tick` — delegates to `GestaltKernelGraph::tick`; no direct `KernelGraph::tick` call (verified by compiler + grep) |
| `crates/sokm-emotion/src/graph.rs` | `EmotionalKernelGraph::tick` — build params from `self.cfg`, call new `tick` |
| `crates/sokm-emotion/src/modality.rs` | Both `Modality` impls delegate to `EmotionalKernelGraph::tick`; no direct `KernelGraph::tick` call |
| `crates/sokm-kernel/benches/kernel.rs` | Update bench call sites |
| `crates/sokm-multimodal/benches/gestalt.rs` | Update bench call sites (calls `GestaltKernelGraph::tick`, which changed signature) |

---

## Task 1: Create branch

- [ ] **Step 1: Verify clean tree**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core status
```

Expected: nothing to commit.

- [ ] **Step 2: Create branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout -b refactor/kernel-tick-params
```

---

## Task 2: Add `KernelTickParams` and change `KernelGraph::tick` signature

- [ ] **Step 1: Add struct and update `tick` in `crates/sokm-kernel/src/graph.rs`**

Above the `impl KernelGraph` block, add:

```rust
/// Grouped parameters for [`KernelGraph::tick`].
///
/// Separates per-call input data (`x`, `class`) from per-tick operation parameters
/// that are constant across all activations in a tick loop.
pub struct KernelTickParams<'a> {
    pub current_tick: u64,
    pub sokm_cfg: &'a SokmConfig,
    pub kernel_cfg: &'a KernelConfig,
    pub decay: DecayMode,
}
```

Change the `tick` signature from:

```rust
pub fn tick(
    &mut self,
    x: &[f64],
    class: Option<u32>,
    current_tick: u64,
    sokm_cfg: &SokmConfig,
    kernel_cfg: &KernelConfig,
    decay: DecayMode,
) -> KernelTickReport {
```

To:

```rust
pub fn tick(
    &mut self,
    x: &[f64],
    class: Option<u32>,
    params: &KernelTickParams<'_>,
) -> KernelTickReport {
```

Inside the body, replace every reference to the old parameter names:
- `current_tick` → `params.current_tick`
- `sokm_cfg` → `params.sokm_cfg`
- `kernel_cfg` → `params.kernel_cfg`
- `decay` → `params.decay`

- [ ] **Step 2: Build to enumerate all broken call sites**

```bash
cargo build --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```

Expected: many `error[E0061]` / `error[E0308]` errors — one per broken call site. This is intentional. The compiler is giving you the complete migration list.

---

## Task 3: Re-export `KernelTickParams` from `sokm-kernel`

- [ ] **Step 1: Edit `crates/sokm-kernel/src/lib.rs`**

Find the block that re-exports from `graph`:
```rust
pub use crate::graph::{KernelGraph, KernelTickReport, ...};
```

Add `KernelTickParams` to the same re-export line (or add a new `pub use` for it). Exact form depends on what's already there — just ensure `KernelTickParams` is public from the crate root.

---

## Task 4: Migrate `ConfiguredModality::tick` in `sokm-kernel/src/modality.rs`

Current code (lines 47–55):

```rust
fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
    let report = self.graph.tick(
        x,
        input.class,
        input.event_time,
        &self.sokm_cfg,
        &self.kernel_cfg,
        DecayMode::Apply,
    );
```

Replace the `self.graph.tick(...)` call with:

```rust
fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
    let params = KernelTickParams {
        current_tick: input.event_time,
        sokm_cfg: &self.sokm_cfg,
        kernel_cfg: &self.kernel_cfg,
        decay: DecayMode::Apply,
    };
    let report = self.graph.tick(x, input.class, &params);
```

Add `use crate::{KernelTickParams};` (or `sokm_kernel::KernelTickParams`) at the top of the file if not already in scope.

---

## Task 5: Migrate `GestaltKernelGraph::tick` and fix redundant `compute_scores`

Current code (lines 134–143 in `crates/sokm-multimodal/src/graph.rs`):

```rust
let (x1, x2) = x.split_at(self.dim1);
let r1 = self
    .modal1
    .tick(x1, class, current_tick, &cfg.sokm, &cfg.kernel, decay);
let r2 = self
    .modal2
    .tick(x2, class, current_tick, &cfg.sokm, &cfg.kernel, decay);

let scores1 = compute_scores(self.modal1.kernels(), x1);
let scores2 = compute_scores(self.modal2.kernels(), x2);
```

Replace with:

```rust
let (x1, x2) = x.split_at(self.dim1);
let params = KernelTickParams {
    current_tick,
    sokm_cfg: &cfg.sokm,
    kernel_cfg: &cfg.kernel,
    decay,
};
let r1 = self.modal1.tick(x1, class, &params);
let r2 = self.modal2.tick(x2, class, &params);

let activated1: Vec<(usize, Option<u32>)> = r1.scores
    .iter()
    .enumerate()
    .filter(|&(_, &s)| s > 0.0)
    .map(|(i, _)| (i, self.modal1.kernels().class_opt(i)))
    .collect();

let activated2: Vec<(usize, Option<u32>)> = r2.scores
    .iter()
    .enumerate()
    .filter(|&(_, &s)| s > 0.0)
    .map(|(i, _)| (i, self.modal2.kernels().class_opt(i)))
    .collect();
```

Then remove the old `activated1`/`activated2` blocks that follow (they were built from `scores1`/`scores2`). Move `r1` and `r2` into `GestaltTickReport` at the end as before — borrowing `.scores` for the filter chains above does not consume them.

`r1.scores` and `r2.scores` are the post-tick Gaussian scores already computed inside each `tick()` call. The previous `compute_scores` calls were a redundant O(N·D) scan each. No intermediate bindings or `.clone()` needed. Remove the old `scores1`/`scores2` bindings and the `compute_scores` import from this file.

Verify `compute_scores` is unused after the change:

```bash
grep -n "compute_scores" /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-multimodal/src/graph.rs
```

Expected: no output (or only in comments). Remove the import if present.

Also update `GestaltKernelGraph::tick`'s own signature — the `current_tick` and `decay` params are now passed via `KernelTickParams` at call sites, but `GestaltKernelGraph::tick` itself still takes them as plain args (it is not `KernelGraph::tick`). Do **not** change `GestaltKernelGraph::tick`'s public signature in this task — that is a separate improvement. Only fix the internal call to `modal1.tick`/`modal2.tick`.

---

## Task 6: Migrate `EmotionalKernelGraph::tick` in `sokm-emotion/src/graph.rs`

Current code (lines 168–175):

```rust
let report = self.graph.tick(
    x,
    class,
    current_tick,
    &self.cfg.sokm,
    &self.cfg.kernel,
    decay,
);
```

Replace with:

```rust
let params = sokm_kernel::KernelTickParams {
    current_tick,
    sokm_cfg: &self.cfg.sokm,
    kernel_cfg: &self.cfg.kernel,
    decay,
};
let report = self.graph.tick(x, class, &params);
```

---

## Task 7: Update test call sites in `sokm-kernel/src/graph.rs`

All test calls currently use the old 6-arg form:

```rust
g.tick(&[1.0], Some(0), 1, &sokm_cfg(), &cfg, DecayMode::Apply);
```

Need to become:

```rust
g.tick(&[1.0], Some(0), &KernelTickParams {
    current_tick: 1,
    sokm_cfg: &sokm_cfg(),
    kernel_cfg: &cfg,
    decay: DecayMode::Apply,
});
```

There are ~80+ test call sites in this file. The compiler errors from Task 2 Step 2 enumerate every one. Fix them all. A search-and-replace approach will not work because tick arguments vary per test — fix mechanically following the compiler output.

Consider adding a test helper to reduce repetition:

```rust
#[cfg(test)]
fn tp(current_tick: u64, sokm_cfg: &SokmConfig, kernel_cfg: &KernelConfig, decay: DecayMode) -> KernelTickParams<'_> {
    KernelTickParams { current_tick, sokm_cfg, kernel_cfg, decay }
}
```

Then tests become:
```rust
g.tick(&[1.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
```

This is optional but reduces per-test noise significantly.

---

## Task 8: Update bench call sites

- [ ] **Step 1: Fix `crates/sokm-kernel/benches/kernel.rs`**

Existing bench calls (lines ~107, 124, 21):
```rust
g.tick(&x, Some(0), 9999, &sokm_cfg, &kernel_cfg, DecayMode::Apply)
```

Become:
```rust
g.tick(&x, Some(0), &KernelTickParams {
    current_tick: 9999,
    sokm_cfg: &sokm_cfg,
    kernel_cfg: &kernel_cfg,
    decay: DecayMode::Apply,
})
```

- [ ] **Step 2: Verify `crates/sokm-multimodal/benches/gestalt.rs` needs no changes**

`GestaltKernelGraph::tick` signature is unchanged in this plan. Confirm all bench calls go through it (not `KernelGraph::tick` directly):

```bash
grep -n "KernelGraph\|modal1\.tick\|modal2\.tick" \
  /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-multimodal/benches/gestalt.rs
```

Expected: no output. If any hit appears, that bench file calls `KernelGraph::tick` directly and needs migration.

---

## Task 9: Build, test, commit

- [ ] **Step 1: Verify `sokm-multimodal/src/modality.rs` has no direct `KernelGraph::tick` calls**

```bash
grep -n "KernelGraph\|KernelTickParams" \
  /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-multimodal/src/modality.rs
```

Expected: no output. This file calls `GestaltKernelGraph::tick` only. If a hit appears, migrate it the same way as Task 4.

- [ ] **Step 2: Full build**

```bash
cargo build --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```

Expected: no errors.

- [ ] **Step 3: Clippy**

```bash
cargo clippy --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -- -D warnings 2>&1 | grep "^error\["
```

Expected: no errors. If clippy warns about unused `compute_scores` import in `graph.rs` (multimodal), remove it.

- [ ] **Step 4: Tests**

```bash
cargo test --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | tail -5
```

Expected: all pass. Count should be same as before (no tests added or removed).

- [ ] **Step 5: Commit**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm-kernel/src/graph.rs \
  crates/sokm-kernel/src/lib.rs \
  crates/sokm-kernel/src/modality.rs \
  crates/sokm-multimodal/src/graph.rs \
  crates/sokm-emotion/src/graph.rs \
  crates/sokm-kernel/benches/kernel.rs
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit \
  -m "refactor(kernel): KernelTickParams groups config params in tick; drop redundant compute_scores in GestaltKernelGraph"
```
