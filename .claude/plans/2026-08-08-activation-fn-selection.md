# Activation Function Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `ActivationFn` enum to `KernelConfig` so callers can select `Gaussian` (default, existing) or `Compact` (no `exp()`, Hoya Eq 3.10) at configuration time, available on all modalities.

**Architecture:** `ActivationFn` lives in `sokm-kernel/src/config.rs`. `compute_scores` in `growth.rs` gains a `kernel_cfg` param and branches on `activation_fn`. All callers thread `kernel_cfg` through — compile-guided migration. `propagate_soft` and `max_activation` gain `kernel_cfg` params (breaking API change, acceptable in 0.4.0 window). SIMD path: for `Compact`, fall back to scalar `compute_scores` — `compact` is pure arithmetic and LLVM auto-vectorises it; no new SIMD batch needed.

**Tech Stack:** Rust, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

---

### Task 1: Create branch

**Files:** none

- [ ] **Step 1: Create branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout develop
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout -b feat/activation-fn-selection
```

---

### Task 2: Add `ActivationFn` to `KernelConfig`

**Files:**
- Modify: `crates/sokm-kernel/src/config.rs`

- [ ] **Step 1: Add `ActivationFn` enum before `KernelConfig` struct**

```rust
/// Kernel activation function. Selects how similarity K_i(x) is computed.
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ActivationFn {
    /// Gaussian kernel: K_i(x) = exp(−‖x−c_i‖²/σ_i²). [Hoya Eq 3.8]
    /// Default. Smooth, unbounded support. Requires exp() per kernel per tick.
    #[default]
    Gaussian,
    /// Compact polynomial kernel: K_i(x) = (1−‖x−c_i‖²/(q·σ_i²))² if inside support, else 0.
    /// [Hoya Eq 3.9] No exp() call — cheaper at large kernel counts.
    /// Uses KernelConfig::q as cutoff ratio (default 2.67; Hoya Eq 3.10 defines q).
    Compact,
}
```

- [ ] **Step 2: Add `activation_fn` field to `KernelConfig`**

In the `KernelConfig` struct, add after `label_inherit_threshold`:

```rust
    /// Activation function for kernel similarity scoring.
    /// Default: `Gaussian`. Switch to `Compact` to eliminate exp() at large kernel counts.
    #[cfg_attr(feature = "serde", serde(default))]
    pub activation_fn: ActivationFn,
```

- [ ] **Step 3: Add `Gaussian` as default in `Default` impl**

In `impl Default for KernelConfig`, add:

```rust
            activation_fn: ActivationFn::Gaussian,
```

- [ ] **Step 4: Add test for compact activation fn is valid**

In the `#[cfg(test)]` module:

```rust
    #[test]
    fn compact_activation_fn_valid() {
        let cfg = KernelConfig {
            activation_fn: ActivationFn::Compact,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }
```

- [ ] **Step 5: Build check**

```bash
cargo build --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -p sokm-kernel
```

Expected: compiles clean.

---

### Task 3: Update `compute_scores`, `max_activation`, `should_grow_direct` in `growth.rs`

**Files:**
- Modify: `crates/sokm-kernel/src/growth.rs`

- [ ] **Step 1: Add `activation::compact` import**

Change the existing import:
```rust
use crate::activation::gaussian;
```
To:
```rust
use crate::activation::{compact, gaussian};
```

- [ ] **Step 2: Update `compute_scores` signature and body**

Old:
```rust
pub fn compute_scores(store: &impl KernelStore, x: &[f64]) -> Vec<f64> {
    debug_assert!(
        x.iter().all(|v| v.is_finite()),
        "compute_scores: input x contains non-finite values: {x:?}"
    );
    (0..store.len())
        .map(|i| {
            if store.is_extinct(i) {
                0.0
            } else {
                gaussian(x, store.centroid(i), store.sigma(i))
            }
        })
        .collect()
}
```

New:
```rust
pub fn compute_scores(store: &impl KernelStore, x: &[f64], cfg: &KernelConfig) -> Vec<f64> {
    debug_assert!(
        x.iter().all(|v| v.is_finite()),
        "compute_scores: input x contains non-finite values: {x:?}"
    );
    (0..store.len())
        .map(|i| {
            if store.is_extinct(i) {
                0.0
            } else {
                match cfg.activation_fn {
                    crate::config::ActivationFn::Gaussian => {
                        gaussian(x, store.centroid(i), store.sigma(i))
                    }
                    crate::config::ActivationFn::Compact => {
                        compact(x, store.centroid(i), store.sigma(i), cfg.q)
                    }
                }
            }
        })
        .collect()
}
```

- [ ] **Step 3: Update `max_activation` signature**

Old:
```rust
pub fn max_activation(store: &impl KernelStore, x: &[f64]) -> f64 {
    compute_scores(store, x).iter().cloned().fold(0.0, f64::max)
}
```

New:
```rust
pub fn max_activation(store: &impl KernelStore, x: &[f64], cfg: &KernelConfig) -> f64 {
    compute_scores(store, x, cfg).iter().cloned().fold(0.0, f64::max)
}
```

- [ ] **Step 4: Update `should_grow_direct` to use `compute_scores`**

Note: this is a behaviour change, not a mechanical refactor. The new implementation
delegates to `compute_scores`, which branches on `activation_fn`. `should_grow_direct`
will now use the Compact kernel when `cfg.activation_fn == Compact`. This is intentional
and correct — growth gating must use the same activation as scoring — but reviewers
should verify the `Compact` threshold semantics: a kernel at its support boundary scores
exactly 0.0, which is `< theta_k`, so boundary-case growth is suppressed only when
inside support. Different from Gaussian, which approaches 0 asymptotically.

Old:
```rust
pub fn should_grow_direct(store: &impl KernelStore, x: &[f64], cfg: &KernelConfig) -> bool {
    (0..store.len()).all(|i| {
        store.is_extinct(i) || gaussian(x, store.centroid(i), store.sigma(i)) < cfg.theta_k
    })
}
```

New:
```rust
pub fn should_grow_direct(store: &impl KernelStore, x: &[f64], cfg: &KernelConfig) -> bool {
    compute_scores(store, x, cfg)
        .iter()
        .enumerate()
        .all(|(i, &s)| store.is_extinct(i) || s < cfg.theta_k)
}
```

- [ ] **Step 5: Update all internal test calls to `compute_scores` in `growth.rs`**

Every `compute_scores(&store, &x)` in the test module becomes `compute_scores(&store, &x, &cfg())` where `cfg()` is the existing test helper returning `KernelConfig::default()`.

Also update `should_grow_direct` test calls — they already pass `&cfg()`, no change needed there.

- [ ] **Step 6: Build check**

```bash
cargo build --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -p sokm-kernel 2>&1 | head -40
```

Expected: errors only from callers not yet updated — NOT from `growth.rs` itself.

---

### Task 4: Update `KernelGraph` in `graph.rs`

**Files:**
- Modify: `crates/sokm-kernel/src/graph.rs`

- [ ] **Step 1: Update `compute_scores_simd` to handle `Compact`**

Old:
```rust
    #[cfg(feature = "simd")]
    fn compute_scores_simd(&mut self, x: &[f64]) -> Vec<f64> {
        use crate::activation::batch_gaussian_simd;
        let d = x.len();
        if !self.cache_valid {
            self.rebuild_cache(d);
        }
        let n = self.kernels.len();
        if n == 0 {
            return Vec::new();
        }
        let mut scores = batch_gaussian_simd(&self.centroids_cache, &self.sigmas_cache, x);
        // Apply extinct mask — SIMD loop scores all kernels; zero extinct post-pass.
        for (i, score) in scores.iter_mut().enumerate().take(n) {
            if self.kernels.is_extinct(i) {
                *score = 0.0;
            }
        }
        scores
    }
```

New:
```rust
    #[cfg(feature = "simd")]
    fn compute_scores_simd(&mut self, x: &[f64], kernel_cfg: &KernelConfig) -> Vec<f64> {
        use crate::activation::batch_gaussian_simd;
        use crate::config::ActivationFn;
        // Compact is pure arithmetic — LLVM auto-vectorises scalar path; no SIMD batch needed.
        if kernel_cfg.activation_fn != ActivationFn::Gaussian {
            return compute_scores(&self.kernels, x, kernel_cfg);
        }
        let d = x.len();
        if !self.cache_valid {
            self.rebuild_cache(d);
        }
        let n = self.kernels.len();
        if n == 0 {
            return Vec::new();
        }
        let mut scores = batch_gaussian_simd(&self.centroids_cache, &self.sigmas_cache, x);
        // Apply extinct mask — SIMD loop scores all kernels; zero extinct post-pass.
        for (i, score) in scores.iter_mut().enumerate().take(n) {
            if self.kernels.is_extinct(i) {
                *score = 0.0;
            }
        }
        scores
    }
```

- [ ] **Step 2: Update `tick()` non-simd path**

Find in `tick()`:
```rust
        #[cfg(not(feature = "simd"))]
        let scores = compute_scores(&self.kernels, x);
```

Change to:
```rust
        #[cfg(not(feature = "simd"))]
        let scores = compute_scores(&self.kernels, x, kernel_cfg);
```

- [ ] **Step 3: Update `tick()` simd path**

Find:
```rust
        #[cfg(feature = "simd")]
        let scores = self.compute_scores_simd(x);
```

Change to:
```rust
        #[cfg(feature = "simd")]
        let scores = self.compute_scores_simd(x, kernel_cfg);
```

- [ ] **Step 4: Update `propagate` signature and body**

Old:
```rust
    pub fn propagate(
        &self,
        x: &[f64],
        kernel_cfg: &KernelConfig,
        sokm_cfg: &SokmConfig,
    ) -> Vec<(usize, f64)> {
        let scores = compute_scores(&self.kernels, x);
```

New:
```rust
    pub fn propagate(
        &self,
        x: &[f64],
        kernel_cfg: &KernelConfig,
        sokm_cfg: &SokmConfig,
    ) -> Vec<(usize, f64)> {
        let scores = compute_scores(&self.kernels, x, kernel_cfg);
```

- [ ] **Step 5: Update `propagate_soft` signature and body**

Old:
```rust
    pub fn propagate_soft(&self, x: &[f64], sokm_cfg: &SokmConfig) -> Vec<(usize, f64)> {
        let kernel_activations: Vec<(usize, f64)> = compute_scores(&self.kernels, x)
```

New:
```rust
    pub fn propagate_soft(&self, x: &[f64], kernel_cfg: &KernelConfig, sokm_cfg: &SokmConfig) -> Vec<(usize, f64)> {
        let kernel_activations: Vec<(usize, f64)> = compute_scores(&self.kernels, x, kernel_cfg)
```

- [ ] **Step 6: Update `propagate_soft` test callers in `graph.rs`**

All test calls to `g.propagate_soft(&x, &sokm_cfg())` (lines ~662, 810, 818, 820, 1321) gain a `kernel_cfg` arg. Change each:
```rust
g.propagate_soft(&[...], &sokm_cfg())
```
To:
```rust
g.propagate_soft(&[...], &KernelConfig::default(), &sokm_cfg())
```

The test module already imports `KernelConfig` — no new import needed.

- [ ] **Step 7: Build check**

```bash
cargo build --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -p sokm-kernel 2>&1 | head -40
```

Expected: remaining errors in `query.rs`, `modality.rs`, callers outside this crate.

---

### Task 5: Update `query.rs` and `modality.rs` in `sokm-kernel`

**Files:**
- Modify: `crates/sokm-kernel/src/query.rs`
- Modify: `crates/sokm-kernel/src/modality.rs`
- Modify: `crates/sokm-kernel/src/lib.rs`

- [ ] **Step 1: Update `best_match` in `query.rs`**

Find:
```rust
    let direct = compute_scores(store, x);
```

Change to:
```rust
    let direct = compute_scores(store, x, kernel_cfg);
```

`kernel_cfg` is already a param — no signature change needed.

- [ ] **Step 2: Update `score()` in `modality.rs`**

Find the `compute_scores` call in `sokm-kernel/src/modality.rs`:
```rust
        compute_scores(self.graph.kernels(), x)
```

Change to:
```rust
        compute_scores(self.graph.kernels(), x, &self.kernel_cfg)
```

`ConfiguredModality` has `pub kernel_cfg: KernelConfig` directly — no `.cfg` wrapper.

- [ ] **Step 3: Re-export `ActivationFn` in `lib.rs`**

Find the existing re-exports in `crates/sokm-kernel/src/lib.rs` and add:

```rust
pub use config::ActivationFn;
```

- [ ] **Step 4: Build check**

```bash
cargo build --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -p sokm-kernel 2>&1 | head -40
```

Expected: `sokm-kernel` clean. Errors in `sokm-emotion`, `sokm-multimodal`.

---

### Task 6: Update `sokm-emotion` and `sokm-multimodal`

**Files:**
- Modify: `crates/sokm-emotion/src/modality.rs`
- Modify: `crates/sokm-emotion/src/graph.rs`
- Modify: `crates/sokm-multimodal/src/graph.rs`

- [ ] **Step 1: Update `EmotionalKernelGraph` impl of `Modality::score()` in `sokm-emotion/src/modality.rs`**

There are two `Modality` impls in this file. The first is for `EmotionalKernelGraph` directly (line ~13), the second for `EmotionalConfiguredModality` (line ~77, delegates to `self.graph.score(x)` which resolves to the first).

Find in the first impl:
```rust
        sokm_kernel::compute_scores(self.graph.kernels(), x)
```

Change to:
```rust
        sokm_kernel::compute_scores(self.graph.kernels(), x, &self.cfg.kernel)
```

`EmotionalKernelGraph` has `pub(crate) cfg: EmotionalGraphConfig` and `EmotionalGraphConfig` has `kernel: KernelConfig`.

- [ ] **Step 2: Update `propagate_soft` callers in `sokm-emotion/src/graph.rs`**

`EmotionalKernelGraph` wraps `KernelGraph` as `self.graph`. Two callers:

Line ~126 (stored config):
```rust
        self.graph.propagate_soft(x, &self.cfg.sokm)
```
Change to:
```rust
        self.graph.propagate_soft(x, &self.cfg.kernel, &self.cfg.sokm)
```

Line ~130 (explicit cfg override, `propagate_soft_with_cfg`):
```rust
        self.graph.propagate_soft(x, cfg)
```
Change to:
```rust
        self.graph.propagate_soft(x, &self.cfg.kernel, cfg)
```

`self.cfg.kernel` is the stored `KernelConfig`; the second arg to `propagate_soft` is now `kernel_cfg`, the third is `sokm_cfg`.

Also update the test at line ~884 and ~892 that call `g.propagate_soft(x)` and `g.propagate_soft_with_cfg(x, &low_gamma_cfg)` — add `&kernel_cfg_default` as the second arg where needed.

`EmotionalKernelGraph::max_activation` (line ~132) delegates to `sokm_kernel::max_activation`:
```rust
    pub fn max_activation(&self, x: &[f64]) -> f64 {
        sokm_kernel::max_activation(self.graph.kernels(), x)
    }
```
Change to:
```rust
    pub fn max_activation(&self, x: &[f64]) -> f64 {
        sokm_kernel::max_activation(self.graph.kernels(), x, &self.cfg.kernel)
    }
```

`EmotionalKernelGraph`'s own `max_activation` signature stays unchanged — callers pass no cfg, the wrapper reads it from `self.cfg.kernel`.

- [ ] **Step 3: Update `GestaltKernelGraph::score()` signature**

`GestaltKernelGraph` is a stateless-config primitive — every method takes cfg at call time. Adding a stored field would break that contract. Instead, add `kernel_cfg: &KernelConfig` to `score()` — consistent with the other breaking changes in this plan.

In `crates/sokm-multimodal/src/graph.rs`, find:
```rust
    pub fn score(&self, x: &[f64]) -> Vec<(usize, f64)> {
        let (x1, x2) = x.split_at(self.dim1);
        let offset = self.modal1.kernel_count();
        let mut scores: Vec<(usize, f64)> = compute_scores(self.modal1.kernels(), x1)
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .collect();
        scores.extend(
            compute_scores(self.modal2.kernels(), x2)
                .into_iter()
                .enumerate()
                .filter(|&(_, s)| s > 0.0)
                .map(|(i, s)| (i + offset, s)),
        );
        scores
    }
```

Change to:
```rust
    pub fn score(&self, x: &[f64], kernel_cfg: &KernelConfig) -> Vec<(usize, f64)> {
        let (x1, x2) = x.split_at(self.dim1);
        let offset = self.modal1.kernel_count();
        let mut scores: Vec<(usize, f64)> = compute_scores(self.modal1.kernels(), x1, kernel_cfg)
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .collect();
        scores.extend(
            compute_scores(self.modal2.kernels(), x2, kernel_cfg)
                .into_iter()
                .enumerate()
                .filter(|&(_, s)| s > 0.0)
                .map(|(i, s)| (i + offset, s)),
        );
        scores
    }
```

- [ ] **Step 4: Update `compute_scores` calls in `recall_from()` and `score()` callers**

`recall_from()` (lines ~215, 217) already has `cfg: &GestaltConfig` in scope:
```rust
        let activated: Vec<(usize, f64)> = if src == 0 {
            compute_scores(self.modal1.kernels(), x)
        } else {
            compute_scores(self.modal2.kernels(), x)
        }
```
Change to:
```rust
        let activated: Vec<(usize, f64)> = if src == 0 {
            compute_scores(self.modal1.kernels(), x, &cfg.kernel)
        } else {
            compute_scores(self.modal2.kernels(), x, &cfg.kernel)
        }
```

Update `score()` callers — there is one in `sokm-multimodal/src/modality.rs` (line ~46):
```rust
        self.graph.score(x)
```
Change to:
```rust
        self.graph.score(x, &self.cfg.kernel)
```

`ConfiguredGestaltModality` has `pub cfg: GestaltConfig` — `self.cfg.kernel` is the right path.

- [ ] **Step 5: Build check**

```bash
cargo build --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml --workspace 2>&1 | head -60
```

Expected: only examples and benches remaining.

---

### Task 7: Update examples and benches

**Files:**
- Modify: `crates/sokm-kernel/examples/category_formation.rs`
- Modify: `crates/sokm-kernel/benches/kernel.rs`

- [ ] **Step 1: Update `category_formation.rs`**

Find:
```rust
        let scores = compute_scores(graph.kernels(), x);
```

Change to:
```rust
        let scores = compute_scores(graph.kernels(), x, &cfg);
```

where `cfg` is the `KernelConfig` already in scope. Verify variable name.

- [ ] **Step 2: Update `kernel.rs` bench**

Find the scalar baseline in `bench_compute_scores_simd_vs_scalar` (~line 139) and any other `compute_scores` calls. Add `&cfg` or `&KernelConfig::default()` as third argument.

- [ ] **Step 3: Full workspace build**

```bash
cargo build --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml --workspace 2>&1
```

Expected: clean.

---

### Task 8: Tests, clippy, commit

**Files:** No new files

- [ ] **Step 1: Run full workspace tests**

```bash
cargo test --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml --workspace
```

Expected: all pass.

- [ ] **Step 2: Add `compact` activation scoring test to `growth.rs`**

In `growth.rs` test module, add after `compute_scores_returns_vec_of_store_len`. The existing tests use `DefaultKernelStore` and `store.push(&[...], sigma, class)` — use the same pattern:

```rust
    #[test]
    fn compute_scores_compact_returns_one_at_centroid() {
        let mut store = DefaultKernelStore::new();
        store.push(&[0.0, 0.0], 1.0, Some(0));
        let cfg = KernelConfig {
            activation_fn: ActivationFn::Compact,
            ..KernelConfig::default()
        };
        let scores = compute_scores(&store, &[0.0, 0.0], &cfg);
        assert!((scores[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn compute_scores_compact_zero_outside_support() {
        let mut store = DefaultKernelStore::new();
        store.push(&[0.0], 1.0, Some(0));
        let cfg = KernelConfig {
            activation_fn: ActivationFn::Compact,
            ..KernelConfig::default()
        };
        // dist²=100 >> q*sigma²=2.67 → outside support → 0.0
        let scores = compute_scores(&store, &[10.0], &cfg);
        assert_eq!(scores[0], 0.0);
    }
```

Add `use crate::config::ActivationFn;` to the test module imports.

- [ ] **Step 3: Run tests again**

```bash
cargo test --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml --workspace
```

Expected: all pass including new tests.

- [ ] **Step 4: Clippy**

```bash
cargo clippy --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml --workspace -- -D warnings
```

Expected: clean.

- [ ] **Step 5: Update CHANGELOG**

In `CHANGELOG.md` under `## [Unreleased]`, add to `### Added`:
```markdown
- `ActivationFn` enum in `sokm-kernel` — `Gaussian` (default) or `Compact` (Hoya Eq 3.10, no `exp()`); set via `KernelConfig::activation_fn`; available on all modalities
```

Add to `### Changed`:
```markdown
- `compute_scores(store, x, cfg)` — gains `cfg: &KernelConfig` param (breaking)
- `max_activation(store, x, cfg)` — gains `cfg: &KernelConfig` param (breaking)
- `KernelGraph::propagate_soft(x, kernel_cfg, sokm_cfg)` — gains `kernel_cfg: &KernelConfig` param (breaking)
- `GestaltKernelGraph::score(x, kernel_cfg)` — gains `kernel_cfg: &KernelConfig` param (breaking)
```

- [ ] **Step 6: Commit**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm-kernel/src/config.rs \
  crates/sokm-kernel/src/growth.rs \
  crates/sokm-kernel/src/graph.rs \
  crates/sokm-kernel/src/query.rs \
  crates/sokm-kernel/src/modality.rs \
  crates/sokm-kernel/src/lib.rs \
  crates/sokm-emotion/src/modality.rs \
  crates/sokm-emotion/src/graph.rs \
  crates/sokm-multimodal/src/graph.rs \
  crates/sokm-multimodal/src/modality.rs \
  crates/sokm-kernel/examples/category_formation.rs \
  crates/sokm-kernel/benches/kernel.rs \
  CHANGELOG.md
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit -m "feat(kernel): add ActivationFn selection — Gaussian (default) or Compact (no exp())"
```

- [ ] **Step 7: Write status doc**

Write `.claude/plans/2026-08-08-activation-fn-selection-status.md` with:
- Tasks completed vs skipped
- Any deviations from plan
- Final test count
- Commit SHA
