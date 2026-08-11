# Defensive Asserts and Validation Bundle

> **For agentic workers:** Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Close four silent failure modes with `debug_assert!` guards and one `validate()` gap with a hard error. Delete three now-resolved improvement docs.

**Architecture:** All changes are purely additive in release builds (zero cost). One breaking change: `KernelConfig::validate()` now rejects `p1_kernel == 0` — two tests that set this value are updated. Single commit on `fix/defensive-asserts`.

**Branch:** `fix/defensive-asserts`

---

## File Map

| File | Change |
|------|--------|
| `crates/sokm-multimodal/src/network.rs` | Add `last_event_time: Vec<u64>`; `debug_assert!` monotonicity in `tick`; rustdoc on tick anchoring |
| `crates/sokm-multimodal/src/graph.rs` | Add `last_tick: u64` (`serde(skip)`); `debug_assert!` monotonicity in `tick` |
| `crates/sokm-kernel/src/config.rs` | Add `InvalidP1Kernel` variant; validate `p1_kernel > 0` |
| `crates/sokm-kernel/src/graph.rs` | Update `newly_born_kernel_not_immediately_extinct` test: `p1_kernel: 0` → `p1_kernel: 1` |
| `crates/sokm-multimodal/src/graph.rs` | Update compact test: `p1_kernel: 0` → `p1_kernel: 1` |
| `crates/sokm-emotion/src/graph.rs` | `debug_assert!` `e_target` values are finite in `tick` |
| `docs/improvements/modal-network-timestamp-monotonicity.md` | Delete |
| `docs/improvements/sparse-edge-store-invariant.md` | Delete (already implemented at `sparse.rs:245`) |
| `docs/improvements/p1-kernel-zero-behavior.md` | Delete |

---

## Task 1: Create branch

- [ ] **Step 1: Verify clean tree**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core status
```

Expected: nothing to commit, on `develop`.

- [ ] **Step 2: Create branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout -b fix/defensive-asserts
```

---

## Task 2: `ModalNetwork` timestamp monotonicity (`network.rs`)

- [ ] **Step 1: Add `last_event_time` field**

In `crates/sokm-multimodal/src/network.rs`, find the `ModalNetwork` struct:

```rust
pub struct ModalNetwork {
    modalities: Vec<Box<dyn Modality>>,
    cross: HashMap<(usize, usize), CrossEdgeStore>,
    cross_cfg: CrossSokmConfig,
}
```

Replace with:

```rust
pub struct ModalNetwork {
    modalities: Vec<Box<dyn Modality>>,
    cross: HashMap<(usize, usize), CrossEdgeStore>,
    cross_cfg: CrossSokmConfig,
    last_event_time: Vec<u64>,
}
```

- [ ] **Step 2: Init field in `new()`**

Find:

```rust
    pub fn new(cross_cfg: CrossSokmConfig) -> Self {
        Self {
            modalities: Vec::new(),
            cross: HashMap::new(),
            cross_cfg,
        }
    }
```

Replace with:

```rust
    pub fn new(cross_cfg: CrossSokmConfig) -> Self {
        Self {
            modalities: Vec::new(),
            cross: HashMap::new(),
            cross_cfg,
            last_event_time: Vec::new(),
        }
    }
```

- [ ] **Step 3: Grow field in `add_modality()`**

Find:

```rust
    pub fn add_modality(&mut self, modality: Box<dyn Modality>) -> usize {
        let idx = self.modalities.len();
        self.modalities.push(modality);
        idx
    }
```

Replace with:

```rust
    pub fn add_modality(&mut self, modality: Box<dyn Modality>) -> usize {
        let idx = self.modalities.len();
        self.modalities.push(modality);
        self.last_event_time.push(0);
        idx
    }
```

- [ ] **Step 4: Add `debug_assert!` and update rustdoc in `tick()`**

Find the `tick` rustdoc and signature block:

```rust
    /// Advance all modalities one tick, then update all cross edges.
    ///
    /// `xs[i]` is the input vector for modality `i`.
    /// `inputs[i]` carries class and event time for modality `i`.
    ///
    /// # Panics
    /// Panics if `xs.len()` or `inputs.len()` does not equal `modality_count()`.
    pub fn tick(&mut self, xs: &[&[f64]], inputs: &[ModalInput]) -> NetworkTickReport {
        assert_eq!(xs.len(), self.modalities.len(), "xs length must match modality count");
        assert_eq!(inputs.len(), self.modalities.len(), "inputs length must match modality count");

        // Phase 1: tick all modalities.
```

Replace with:

```rust
    /// Advance all modalities one tick, then update all cross edges.
    ///
    /// `xs[i]` is the input vector for modality `i`.
    /// `inputs[i]` carries class and event time for modality `i`.
    ///
    /// Cross-edge strengthen and `prune_inactive` are anchored to `inputs[src].event_time`
    /// for each registered `(src, dst)` edge — the src modality's clock governs the edge.
    /// `event_time` must be non-decreasing per modality across calls; backward time causes
    /// `prune_inactive` to compute `saturating_sub(0)` and silently retain dead edges.
    /// After reconstruction via `ModalNetworkBuilder`, event_time tracking resets to 0 —
    /// the first tick after rebuild always passes.
    ///
    /// # Panics
    /// Panics if `xs.len()` or `inputs.len()` does not equal `modality_count()`.
    pub fn tick(&mut self, xs: &[&[f64]], inputs: &[ModalInput]) -> NetworkTickReport {
        assert_eq!(xs.len(), self.modalities.len(), "xs length must match modality count");
        assert_eq!(inputs.len(), self.modalities.len(), "inputs length must match modality count");

        for (i, input) in inputs.iter().enumerate() {
            debug_assert!(
                input.event_time >= self.last_event_time[i],
                "event_time must be non-decreasing: modality {i} got {} after {}",
                input.event_time,
                self.last_event_time[i]
            );
            self.last_event_time[i] = input.event_time;
        }

        // Phase 1: tick all modalities.
```

- [ ] **Step 5: Build check**

```bash
cargo build -p sokm-multimodal --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```

Expected: no errors.

---

## Task 3: `GestaltKernelGraph` timestamp monotonicity (`graph.rs`)

- [ ] **Step 1: Add `last_tick` field**

In `crates/sokm-multimodal/src/graph.rs`, find the struct fields:

```rust
{
    pub(crate) modal1: KernelGraph<S1, K1>,
    pub(crate) modal2: KernelGraph<S2, K2>,
    pub(crate) cross: CrossEdgeStore,
    pub dim1: usize,  // remain pub — read-only config, no invariant to protect
    pub dim2: usize,  // remain pub — read-only config, no invariant to protect
}
```

Replace with:

```rust
{
    pub(crate) modal1: KernelGraph<S1, K1>,
    pub(crate) modal2: KernelGraph<S2, K2>,
    pub(crate) cross: CrossEdgeStore,
    pub dim1: usize,  // remain pub — read-only config, no invariant to protect
    pub dim2: usize,  // remain pub — read-only config, no invariant to protect
    #[cfg_attr(feature = "serde", serde(skip))]
    last_tick: u64,
}
```

- [ ] **Step 2: Init field in `new()`**

Find the `new()` body:

```rust
        Self {
            modal1: KernelGraph::new(edges1, &cfg.kernel),
            modal2: KernelGraph::new(edges2, &cfg.kernel),
            cross: CrossEdgeStore::new(),
            dim1,
            dim2,
        }
```

Replace with:

```rust
        Self {
            modal1: KernelGraph::new(edges1, &cfg.kernel),
            modal2: KernelGraph::new(edges2, &cfg.kernel),
            cross: CrossEdgeStore::new(),
            dim1,
            dim2,
            last_tick: 0,
        }
```

- [ ] **Step 3: Init field in `with_stores()`**

Find the `with_stores()` body:

```rust
        Self {
            modal1: KernelGraph::with_store(edges1, kernels1, &cfg.kernel),
            modal2: KernelGraph::with_store(edges2, kernels2, &cfg.kernel),
            cross: CrossEdgeStore::new(),
            dim1,
            dim2,
        }
```

Replace with:

```rust
        Self {
            modal1: KernelGraph::with_store(edges1, kernels1, &cfg.kernel),
            modal2: KernelGraph::with_store(edges2, kernels2, &cfg.kernel),
            cross: CrossEdgeStore::new(),
            dim1,
            dim2,
            last_tick: 0,
        }
```

- [ ] **Step 4: Add `debug_assert!` in `tick()`**

Find the existing `assert_eq!` at the start of `GestaltKernelGraph::tick`:

```rust
        assert_eq!(
            x.len(),
            self.dim1 + self.dim2,
            "x.len() must equal self.dim1 + self.dim2 ({} + {} = {})",
            self.dim1,
            self.dim2,
            self.dim1 + self.dim2
        );
        let (x1, x2) = x.split_at(self.dim1);
```

Replace with:

```rust
        assert_eq!(
            x.len(),
            self.dim1 + self.dim2,
            "x.len() must equal self.dim1 + self.dim2 ({} + {} = {})",
            self.dim1,
            self.dim2,
            self.dim1 + self.dim2
        );
        debug_assert!(
            current_tick >= self.last_tick,
            "current_tick must be non-decreasing: got {current_tick} after {}",
            self.last_tick
        );
        self.last_tick = current_tick;
        let (x1, x2) = x.split_at(self.dim1);
```

- [ ] **Step 5: Build check**

```bash
cargo build -p sokm-multimodal --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```

Expected: no errors.

---

## Task 4: `KernelConfig::validate` rejects `p1_kernel == 0` (`config.rs`)

- [ ] **Step 1: Add error variant**

In `crates/sokm-kernel/src/config.rs`, find:

```rust
    #[error("stm_capacity must be > 0")]
    InvalidStmCapacity,
}
```

Replace with:

```rust
    #[error("stm_capacity must be > 0")]
    InvalidStmCapacity,
    #[error("p1_kernel must be > 0 (0 means extinct after one inactive tick, almost never intended)")]
    InvalidP1Kernel,
}
```

- [ ] **Step 2: Add check in `validate()`**

Find:

```rust
        if self.stm_capacity == 0 {
            return Err(KernelConfigError::InvalidStmCapacity);
        }
        Ok(())
```

Replace with:

```rust
        if self.stm_capacity == 0 {
            return Err(KernelConfigError::InvalidStmCapacity);
        }
        if self.p1_kernel == 0 {
            return Err(KernelConfigError::InvalidP1Kernel);
        }
        Ok(())
```

- [ ] **Step 3: Update field doc comment**

Find:

```rust
    /// Inactivity extinction period for kernels, in ticks. [Hoya pp. 80–99, Rule 3]
    /// Kernel inactive for > p1_kernel ticks since last_activated is marked extinct.
    /// Default: u64::MAX — extinction disabled unless caller opts in.
    /// See `KernelTickReport::newly_extinct` for the per-tick count.
    pub p1_kernel: u64,
```

Replace with:

```rust
    /// Inactivity extinction period for kernels, in ticks. [Hoya pp. 80–99, Rule 3]
    /// Kernel inactive for > p1_kernel ticks since last_activated is marked extinct.
    /// Default: u64::MAX — extinction disabled unless caller opts in.
    /// Must be > 0; use small values (e.g. 1–5) for aggressive extinction.
    /// See `KernelTickReport::newly_extinct` for the per-tick count.
    pub p1_kernel: u64,
```

- [ ] **Step 4: Update test in `sokm-kernel/src/graph.rs`**

Find:

```rust
    fn newly_born_kernel_not_immediately_extinct() {
        // Kernel grown this tick has last_activated = current_tick → inactivity = 0 → survives
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg = KernelConfig {
            p1_kernel: 0, // anything > 0 ticks inactive → extinct; 0 itself is the edge
            ..kernel_cfg()
        };
        // tick 5: new kernel born at tick 5, last_activated=5, inactivity=0, NOT > 0 → survives
        let report = g.tick(&[1.0], Some(0), &tp(5, &sokm_cfg(), &cfg, DecayMode::Apply));
        assert!(report.grew);
        assert_eq!(report.newly_extinct, 0);
    }
```

Replace with:

```rust
    fn newly_born_kernel_not_immediately_extinct() {
        // Kernel grown at tick 5 has last_activated=5, inactivity=0, NOT > p1_kernel → survives
        // p1_kernel=1: inactivity must be > 1 to go extinct; inactivity=0 at birth → safe
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg = KernelConfig {
            p1_kernel: 1,
            ..kernel_cfg()
        };
        // tick 5: new kernel born, inactivity=0, NOT > 1 → survives
        let report = g.tick(&[1.0], Some(0), &tp(5, &sokm_cfg(), &cfg, DecayMode::Apply));
        assert!(report.grew);
        assert_eq!(report.newly_extinct, 0);
    }
```

- [ ] **Step 5: Update test in `sokm-multimodal/src/graph.rs`**

Find (around line 549):

```rust
        let cfg = GestaltConfig {
            kernel: KernelConfig {
                p1_kernel: 0,
                theta_k: 0.99,
                ..KernelConfig::default()
            },
```

Replace with:

```rust
        let cfg = GestaltConfig {
            kernel: KernelConfig {
                p1_kernel: 1,
                theta_k: 0.99,
                ..KernelConfig::default()
            },
```

- [ ] **Step 6: Add `p1_kernel_zero_is_invalid` test in `config.rs`**

In the `tests` module of `crates/sokm-kernel/src/config.rs`, after the `zero_stm_capacity_is_invalid` test, add:

```rust
    #[test]
    fn p1_kernel_zero_is_invalid() {
        let cfg = KernelConfig { p1_kernel: 0, ..KernelConfig::default() };
        assert!(cfg.validate().is_err());
    }
```

- [ ] **Step 8: Build check**

```bash
cargo build --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```

Expected: no errors.

---

## Task 5: `e_target` finiteness assert (`emotion/src/graph.rs`)

- [ ] **Step 1: Add `debug_assert!` in `EmotionalKernelGraph::tick`**

In `crates/sokm-emotion/src/graph.rs`, find the start of `tick()` body (after the signature and before Step 1 comment):

```rust
        e_target: [f64; 2],
        current_tick: u64,
        decay: DecayMode,
    ) -> EmotionalTickReport {
        // Step 1
        let params = sokm_kernel::KernelTickParams {
```

Replace with:

```rust
        e_target: [f64; 2],
        current_tick: u64,
        decay: DecayMode,
    ) -> EmotionalTickReport {
        debug_assert!(
            e_target[0].is_finite() && e_target[1].is_finite(),
            "e_target must be finite: got [{}, {}]",
            e_target[0],
            e_target[1]
        );
        // Step 1
        let params = sokm_kernel::KernelTickParams {
```

- [ ] **Step 2: Build check**

```bash
cargo build -p sokm-emotion --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```

Expected: no errors.

---

## Task 6: Delete resolved improvement docs

- [ ] **Step 1: Delete three docs**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core rm \
  docs/improvements/modal-network-timestamp-monotonicity.md \
  docs/improvements/sparse-edge-store-invariant.md \
  docs/improvements/p1-kernel-zero-behavior.md
```

Note: `sparse-edge-store-invariant.md` is deleted because the `debug_assert!` it requested was already present in `sparse.rs:245` before this plan. `git rm` stages the deletion directly — no separate `git add` needed in Task 7.

---

## Task 7: Full test suite, clippy, commit

- [ ] **Step 1: Full test suite**

```bash
cargo test --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | tail -10
```

Expected: all pass, same count as before.

- [ ] **Step 2: Clippy**

```bash
cargo clippy --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -- -D warnings 2>&1 | grep "^error\["
```

Expected: no errors.

- [ ] **Step 3: Commit**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm-multimodal/src/network.rs \
  crates/sokm-multimodal/src/graph.rs \
  crates/sokm-kernel/src/config.rs \
  crates/sokm-kernel/src/graph.rs \
  crates/sokm-emotion/src/graph.rs
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit \
  -m "fix(kernel,multimodal,emotion): monotonicity asserts, p1_kernel>0 validation, e_target finiteness"
```
