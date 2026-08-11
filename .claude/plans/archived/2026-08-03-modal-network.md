# ModalNetwork in sokm-multimodal

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `ModalNetwork` and `ModalNetworkBuilder` to `sokm-multimodal` — a synchronous N-modality cross-modal network with arbitrary directed topology.

**Architecture:** New file `crates/sokm-multimodal/src/network.rs`. No existing file is modified except `lib.rs` (new `pub use` entries) and `CHANGELOG.md`. `ModalNetwork` owns `Vec<Box<dyn Modality>>` and a `HashMap<(usize,usize), CrossEdgeStore>`. Two-phase tick: all modalities first, cross-strengthen after. `ModalNetworkBuilder` for reconstruction. No serde on `ModalNetwork` itself — each modality serialises independently. Design: `.claude/design/design-sokm-network.md`.

**Branch:** `feat/modal-network`

---

## File Map

| File | Change |
|------|--------|
| `crates/sokm-multimodal/src/network.rs` | Create — `NetworkTickReport`, `ModalNetwork`, `ModalNetworkBuilder` |
| `crates/sokm-multimodal/src/lib.rs` | Add `pub mod network` + `pub use network::{...}` |
| `CHANGELOG.md` | Add entry under `[Unreleased]` |

---

### Task 1: Create branch

- [ ] **Step 1: Verify working tree clean**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core status
```
Expected: nothing to commit, on `develop`.

- [ ] **Step 2: Create and checkout branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout -b feat/modal-network
```

- [ ] **Step 3: Confirm**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core branch --show-current
```
Expected: `feat/modal-network`

---

### Task 2: Write failing tests

**File:** `crates/sokm-multimodal/src/network.rs`

Create the file with the `#[cfg(test)]` module only — no implementation yet. The module imports will fail to compile until Task 3 adds the types.

- [ ] **Step 1: Create `network.rs` with tests only**

```rust
// Tests live at the bottom of this file after the implementation.
// This stub exists to write failing tests first.

#[cfg(test)]
mod tests {
    use sokm::{HashEdgeStore, ModalInput};
    use sokm_kernel::ConfiguredModality;

    use crate::config::{CrossSokmConfig, GestaltConfig};
    use crate::network::{ModalNetwork, ModalNetworkBuilder, NetworkTickReport};

    fn make_modality() -> ConfiguredModality<HashEdgeStore<usize>> {
        let cfg = GestaltConfig::default();
        ConfiguredModality::new(
            HashEdgeStore::new(),
            cfg.sokm.clone(),
            cfg.kernel.clone(),
        )
    }

    fn make_cross_cfg() -> CrossSokmConfig {
        CrossSokmConfig::default()
    }

    // ── construction ──────────────────────────────────────────────────────

    #[test]
    fn add_modality_returns_sequential_indices() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let i0 = net.add_modality(Box::new(make_modality()));
        let i1 = net.add_modality(Box::new(make_modality()));
        assert_eq!(i0, 0);
        assert_eq!(i1, 1);
        assert_eq!(net.modality_count(), 2);
    }

    #[test]
    fn connect_registers_directed_edge() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);
        // edge a→b exists, b→a does not
        assert_eq!(net.cross_edge_count(a, b), 0); // empty store, no trained edges
        assert_eq!(net.cross_edge_count(b, a), 0); // b→a not registered — returns 0
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn connect_out_of_bounds_panics() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        net.add_modality(Box::new(make_modality()));
        net.connect(0, 99); // 99 out of bounds
    }

    #[test]
    #[should_panic(expected = "already registered")]
    fn connect_duplicate_panics() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);
        net.connect(a, b); // duplicate
    }

    #[test]
    fn has_connection_distinguishes_registered_from_absent() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);
        assert!(net.has_connection(a, b));
        assert!(!net.has_connection(b, a)); // directed — reverse not registered
    }

    #[test]
    fn connections_returns_all_registered_edges() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        let c = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);
        net.connect(b, c);
        let mut edges: Vec<(usize, usize)> = net.connections().collect();
        edges.sort();
        assert_eq!(edges, vec![(0, 1), (1, 2)]);
    }

    // ── tick ──────────────────────────────────────────────────────────────

    #[test]
    fn tick_returns_one_report_per_modality() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        net.add_modality(Box::new(make_modality()));
        net.add_modality(Box::new(make_modality()));

        let xs = [vec![1.0f64], vec![0.5f64]];
        let inputs = [
            ModalInput { class: Some(0), event_time: 0 },
            ModalInput { class: Some(0), event_time: 0 },
        ];
        let report: NetworkTickReport = net.tick(
            &[xs[0].as_slice(), xs[1].as_slice()],
            &inputs,
        );
        assert_eq!(report.modalities.len(), 2);
    }

    #[test]
    #[should_panic(expected = "xs length")]
    fn tick_wrong_xs_length_panics() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        net.add_modality(Box::new(make_modality()));
        net.add_modality(Box::new(make_modality()));
        let inputs = [
            ModalInput { class: None, event_time: 0 },
            ModalInput { class: None, event_time: 0 },
        ];
        net.tick(&[&[1.0f64][..]], &inputs); // only 1 xs for 2 modalities
    }

    #[test]
    fn tick_cross_strengthen_fires_on_co_activation() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);

        // Tick repeatedly with same class to grow kernels and form cross edges.
        for t in 0..10u64 {
            let inputs = [
                ModalInput { class: Some(1), event_time: t },
                ModalInput { class: Some(1), event_time: t },
            ];
            net.tick(&[&[1.0f64], &[1.0f64]], &inputs);
        }
        // After co-activation, cross edges should have formed.
        assert!(net.cross_edge_count(a, b) > 0);
    }

    #[test]
    fn tick_report_event_time_echoed() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        net.add_modality(Box::new(make_modality()));
        let inputs = [ModalInput { class: None, event_time: 42 }];
        let report = net.tick(&[&[1.0f64]], &inputs);
        assert_eq!(report.modalities[0].event_time, 42);
    }

    // ── recall ────────────────────────────────────────────────────────────

    #[test]
    fn recall_empty_without_cross_edge() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        // No connect(a, b) — recall returns empty.
        let result = net.recall(a, &[1.0f64], b);
        assert!(result.is_empty());
    }

    #[test]
    fn recall_returns_results_after_training() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);

        for t in 0..15u64 {
            let inputs = [
                ModalInput { class: Some(1), event_time: t },
                ModalInput { class: Some(1), event_time: t },
            ];
            net.tick(&[&[1.0f64], &[1.0f64]], &inputs);
        }
        let result = net.recall(a, &[1.0f64], b);
        assert!(!result.is_empty());
        // Results must be sorted descending by score.
        for w in result.windows(2) {
            assert!(w[0].1 >= w[1].1);
        }
    }

    #[test]
    fn recall_path_two_hops() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        let c = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);
        net.connect(b, c);

        for t in 0..20u64 {
            let inputs = [
                ModalInput { class: Some(1), event_time: t },
                ModalInput { class: Some(1), event_time: t },
                ModalInput { class: Some(1), event_time: t },
            ];
            net.tick(&[&[1.0f64], &[1.0f64], &[1.0f64]], &inputs);
        }
        let result = net.recall_path(&[1.0f64], &[a, b, c]);
        // After training, two-hop recall should surface something.
        assert!(!result.is_empty());
    }

    #[test]
    #[should_panic(expected = "at least two")]
    fn recall_path_too_short_panics() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        net.add_modality(Box::new(make_modality()));
        net.recall_path(&[1.0f64], &[0]); // path length 1
    }

    #[test]
    fn recall_path_missing_edge_returns_empty() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        let c = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);
        // No connect(b, c) — path a→b→c has no b→c edge.
        let result = net.recall_path(&[1.0f64], &[a, b, c]);
        assert!(result.is_empty());
    }

    // ── compact ───────────────────────────────────────────────────────────

    #[test]
    fn compact_reindexes_cross_edges() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b);

        for t in 0..15u64 {
            let inputs = [
                ModalInput { class: Some(1), event_time: t },
                ModalInput { class: Some(1), event_time: t },
            ];
            net.tick(&[&[1.0f64], &[1.0f64]], &inputs);
        }
        let before = net.cross_edge_count(a, b);
        net.compact(a);
        net.compact(b);
        // Compaction must not silently drop all edges (surviving kernels still link).
        // We just verify it doesn't panic and edges stay consistent.
        let after = net.cross_edge_count(a, b);
        assert!(after <= before); // compact may prune extinct-kernel edges
    }

    // ── builder ───────────────────────────────────────────────────────────

    #[test]
    fn builder_produces_equivalent_network() {
        use crate::cross::CrossEdgeStore;

        let cross_cfg = make_cross_cfg();
        let net = ModalNetworkBuilder::new(cross_cfg.clone())
            .add_modality(Box::new(make_modality()))
            .add_modality(Box::new(make_modality()))
            .restore_cross(0, 1, CrossEdgeStore::new())
            .build();

        assert_eq!(net.modality_count(), 2);
        assert_eq!(net.cross_edge_count(0, 1), 0);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn builder_restore_cross_out_of_bounds_panics() {
        use crate::cross::CrossEdgeStore;

        ModalNetworkBuilder::new(make_cross_cfg())
            .add_modality(Box::new(make_modality()))
            .restore_cross(0, 99, CrossEdgeStore::new()) // 99 out of bounds
            .build();
    }
}
```

- [ ] **Step 2: Verify it fails to compile (types not defined yet)**

```bash
cargo build -p sokm-multimodal --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```
Expected: errors about `network` module not found / types undefined.

---

### Task 3: Implement `ModalNetwork` and `ModalNetworkBuilder`

**File:** `crates/sokm-multimodal/src/network.rs`

Replace the stub with the full implementation (tests remain at the bottom).

- [ ] **Step 1: Write the implementation above the test module**

```rust
use std::collections::HashMap;

use sokm::{ModalInput, Modality, ModalityReport};

use crate::config::CrossSokmConfig;
use crate::cross::{CrossEdgeStore, CrossStore, cross_propagate_soft, cross_strengthen_deltas};

/// Per-tick summary for the full network.
#[non_exhaustive]
pub struct NetworkTickReport {
    /// One report per modality, in registration order.
    pub modalities: Vec<ModalityReport>,
    /// Total cross-modal pairs strengthened this tick, summed over all edges.
    pub cross_strengthened: usize,
    /// Total cross-modal edges pruned this tick, summed over all edges.
    pub cross_pruned: usize,
}

/// N-modality cross-modal associative network.
///
/// Modalities are registered by index (order of `add_modality` calls).
/// Cross edges are directed: `connect(src, dst)` creates a `CrossEdgeStore`
/// from modality `src` to modality `dst`. Call twice for bidirectional association.
///
/// # Tick order
/// All modalities tick first. Cross-edge strengthen/decay/prune runs after.
/// This ensures no modality's tick is influenced by cross-propagation from another
/// modality in the same timestep.
///
/// # Serde
/// Not `Serialize`/`Deserialize` — `Box<dyn Modality>` requires a type registry.
/// Serialize each modality and `CrossEdgeStore` independently; reconstruct via
/// `ModalNetworkBuilder`.
pub struct ModalNetwork {
    modalities: Vec<Box<dyn Modality>>,
    cross: HashMap<(usize, usize), CrossEdgeStore>,
    cross_cfg: CrossSokmConfig,
}

impl ModalNetwork {
    pub fn new(cross_cfg: CrossSokmConfig) -> Self {
        Self {
            modalities: Vec::new(),
            cross: HashMap::new(),
            cross_cfg,
        }
    }

    /// Register a modality. Returns its index.
    pub fn add_modality(&mut self, modality: Box<dyn Modality>) -> usize {
        let idx = self.modalities.len();
        self.modalities.push(modality);
        idx
    }

    /// Add a directed cross-edge store from `src` to `dst`.
    ///
    /// # Panics
    /// Panics if `src` or `dst` is out of bounds, or if the edge is already registered.
    pub fn connect(&mut self, src: usize, dst: usize) {
        assert!(src < self.modalities.len(), "src modality index out of bounds");
        assert!(dst < self.modalities.len(), "dst modality index out of bounds");
        assert!(
            !self.cross.contains_key(&(src, dst)),
            "cross edge ({src}, {dst}) already registered"
        );
        self.cross.insert((src, dst), CrossEdgeStore::new());
    }

    pub fn modality_count(&self) -> usize {
        self.modalities.len()
    }

    /// Number of trained cross-modal edges from `src` to `dst`.
    /// Returns 0 if the edge is not registered OR if the edge is registered but untrained.
    /// Use `has_connection` to distinguish the two cases.
    pub fn cross_edge_count(&self, src: usize, dst: usize) -> usize {
        self.cross.get(&(src, dst)).map(|c| c.edge_count()).unwrap_or(0)
    }

    /// Returns true if a directed cross edge from `src` to `dst` is registered.
    pub fn has_connection(&self, src: usize, dst: usize) -> bool {
        self.cross.contains_key(&(src, dst))
    }

    /// Iterate over all registered directed edges as `(src, dst)` pairs.
    /// Order is unspecified (HashMap iteration).
    pub fn connections(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.cross.keys().copied()
    }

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
        let reports: Vec<ModalityReport> = self
            .modalities
            .iter_mut()
            .zip(xs.iter().zip(inputs.iter()))
            .map(|(m, (x, input))| m.tick(x, input))
            .collect();

        // Phase 2: strengthen, decay, prune all cross edges.
        let decay_factor = (-self.cross_cfg.xi).exp();
        let mut total_strengthened = 0usize;
        let mut total_pruned = 0usize;

        for (&(src, dst), cross) in self.cross.iter_mut() {
            let deltas = cross_strengthen_deltas(
                &reports[src].activated,
                &reports[dst].activated,
                &self.cross_cfg,
            );
            total_strengthened += deltas.len();

            // Timestamp anchored to src's event_time — the edge is driven by the src
            // modality's clock. dst's event_time is intentionally not used here.
            // Callers with divergent clocks should be aware that prune_inactive uses
            // this same t, so staleness is judged from src's perspective.
            let t = inputs[src].event_time;
            cross.strengthen(&deltas, &self.cross_cfg, t);
            cross.scale_all(decay_factor);

            let pruned_w = cross.prune_below(self.cross_cfg.min_weight);
            let pruned_i = cross.prune_inactive(t, self.cross_cfg.p1);
            total_pruned += pruned_w + pruned_i;
        }

        NetworkTickReport {
            modalities: reports,
            cross_strengthened: total_strengthened,
            cross_pruned: total_pruned,
        }
    }

    /// Compact modality at `idx`, reindexing all cross edges that reference it.
    ///
    /// Must only be called between ticks.
    pub fn compact(&mut self, idx: usize) {
        let map = self.modalities[idx].compact();

        for (&(src, dst), cross) in self.cross.iter_mut() {
            match (src == idx, dst == idx) {
                (true, false)  => cross.reindex(&map, &[]),
                (false, true)  => cross.reindex(&[], &map),
                (true, true)   => cross.reindex(&map, &map),
                (false, false) => {}
            }
        }
    }

    /// Recall: score modality `src` with `x`, propagate to `dst` via cross edges.
    ///
    /// Returns `(dst_kernel_idx, score)` sorted descending. Pure — no side effects.
    /// Returns empty if no cross edge `src → dst` is registered.
    pub fn recall(&self, src: usize, x: &[f64], dst: usize) -> Vec<(usize, f64)> {
        let src_scores = self.modalities[src].score(x);
        let cross = match self.cross.get(&(src, dst)) {
            Some(c) => c,
            None => return Vec::new(),
        };
        let mut result = cross_propagate_soft(cross, &src_scores, self.cross_cfg.gamma);
        result.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        result
    }

    /// Multi-hop recall through a chain of modality indices.
    ///
    /// `path` must contain at least two entries. Each consecutive pair must have
    /// a registered cross edge. Returns empty if any edge in the path is missing.
    /// Pure — no side effects.
    ///
    /// Repeated indices (e.g. `[0, 1, 0]`) are allowed and will loop back through
    /// the same modality. This is not guarded against — if you need DAG semantics,
    /// validate the path before calling.
    ///
    /// # Panics
    /// Panics if `path.len() < 2`.
    pub fn recall_path(&self, x: &[f64], path: &[usize]) -> Vec<(usize, f64)> {
        assert!(path.len() >= 2, "path must contain at least two modality indices");

        let mut current: Vec<(usize, f64)> = self.modalities[path[0]].score(x);

        for window in path.windows(2) {
            let (src, dst) = (window[0], window[1]);
            let cross = match self.cross.get(&(src, dst)) {
                Some(c) => c,
                None => return Vec::new(),
            };
            current = cross_propagate_soft(cross, &current, self.cross_cfg.gamma);
        }

        current.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        current
    }
}

/// Builder for reconstructing a `ModalNetwork` from independently serialised components.
pub struct ModalNetworkBuilder {
    network: ModalNetwork,
}

impl ModalNetworkBuilder {
    pub fn new(cross_cfg: CrossSokmConfig) -> Self {
        Self { network: ModalNetwork::new(cross_cfg) }
    }

    pub fn add_modality(mut self, modality: Box<dyn Modality>) -> Self {
        self.network.add_modality(modality);
        self
    }

    /// Restore a previously serialised cross edge store between `src` and `dst`.
    ///
    /// # Panics
    /// Panics if `src` or `dst` is out of bounds.
    pub fn restore_cross(mut self, src: usize, dst: usize, store: CrossEdgeStore) -> Self {
        assert!(src < self.network.modalities.len(), "src modality index out of bounds");
        assert!(dst < self.network.modalities.len(), "dst modality index out of bounds");
        self.network.cross.insert((src, dst), store);
        self
    }

    pub fn build(self) -> ModalNetwork {
        self.network
    }
}
```

- [ ] **Step 2: Wire module into `lib.rs`**

In `crates/sokm-multimodal/src/lib.rs`, add after the existing `pub(crate) mod modality;` line:

```rust
pub(crate) mod network;
```

And add to the `pub use` block:

```rust
pub use network::{ModalNetwork, ModalNetworkBuilder, NetworkTickReport};
```

- [ ] **Step 3: Build — must compile**

```bash
cargo build -p sokm-multimodal --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```
Expected: no errors.

- [ ] **Step 4: Run tests — must pass**

```bash
cargo test -p sokm-multimodal --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | tail -5
```
Expected: all tests pass including the 16 new network tests.

---

### Task 4: Add example

**File:** `crates/sokm-multimodal/examples/modal_network.rs`

- [ ] **Step 1: Create the example**

```rust
//! Three-modality star network: audio + visual both connect to semantic.
//!
//! Demonstrates `ModalNetwork` construction, training, and multi-hop recall.

use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::ConfiguredModality;
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

fn make_modality() -> ConfiguredModality<HashEdgeStore<usize>> {
    let cfg = GestaltConfig::default();
    ConfiguredModality::new(HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())
}

fn main() {
    let cross_cfg = CrossSokmConfig::default();
    let mut net = ModalNetwork::new(cross_cfg);

    let audio    = net.add_modality(Box::new(make_modality()));
    let visual   = net.add_modality(Box::new(make_modality()));
    let semantic = net.add_modality(Box::new(make_modality()));

    net.connect(audio, semantic);
    net.connect(semantic, audio);
    net.connect(visual, semantic);
    net.connect(semantic, visual);

    // Train: present co-occurring stimuli under class 1.
    for t in 0..30u64 {
        let inputs = [
            ModalInput { class: Some(1), event_time: t },
            ModalInput { class: Some(1), event_time: t },
            ModalInput { class: Some(1), event_time: t },
        ];
        let report = net.tick(
            &[&[1.0, 0.0, 0.0, 1.0], &[0.5, 0.5, 0.5, 0.5], &[0.8, 0.2, 0.2, 0.8]],
            &inputs,
        );
        if t % 10 == 9 {
            println!(
                "tick {}: cross_strengthened={} cross_pruned={}",
                t + 1,
                report.cross_strengthened,
                report.cross_pruned,
            );
        }
    }

    // Direct recall: audio cue → semantic activations.
    let semantic_results = net.recall(audio, &[1.0, 0.0, 0.0, 1.0], semantic);
    println!("\naudio → semantic: {} activations", semantic_results.len());
    for (idx, score) in semantic_results.iter().take(3) {
        println!("  kernel[{idx}] score={score:.3}");
    }

    // Two-hop recall: audio → semantic → visual.
    let visual_results = net.recall_path(&[1.0, 0.0, 0.0, 1.0], &[audio, semantic, visual]);
    println!("\naudio → semantic → visual: {} activations", visual_results.len());
    for (idx, score) in visual_results.iter().take(3) {
        println!("  kernel[{idx}] score={score:.3}");
    }

    // Compact after training phase.
    net.compact(audio);
    net.compact(visual);
    net.compact(semantic);
    println!("\ncompact done");
}
```

- [ ] **Step 2: Verify example compiles and runs**

```bash
cargo run -p sokm-multimodal --example modal_network --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml
```
Expected: prints tick progress, activation counts > 0, no panic.

---

### Task 5: Update `CHANGELOG.md`

**File:** `CHANGELOG.md`

- [ ] **Step 1: Add entry under `[Unreleased] ### Added`**

After the last `### Added` item in `[Unreleased]`, append:

```markdown
- `ModalNetwork` in `sokm-multimodal` — synchronous N-modality cross-modal network with arbitrary directed topology; two-phase tick (all modalities first, cross-strengthen after); `recall` and `recall_path` for single- and multi-hop retrieval; `compact` reindexes all cross edges
- `ModalNetworkBuilder` in `sokm-multimodal` — reconstruction builder for deserialized components (each modality serialises independently; network is not `Serialize`)
- `NetworkTickReport` — per-tick summary: one `ModalityReport` per modality, `cross_strengthened`, `cross_pruned`
- Example `modal_network.rs` — three-modality star topology: training, direct recall, two-hop recall, compact
```

---

### Task 6: Full verification and commit

- [ ] **Step 1: Full workspace test**

```bash
cargo test --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | tail -5
```
Expected: ≥388 + 16 new = ≥404 passed, all green.

- [ ] **Step 2: Clippy clean**

```bash
cargo clippy --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -- -D warnings 2>&1 | grep "^error"
```
Expected: no errors.

- [ ] **Step 3: Verify public API visible**

```bash
grep -n "ModalNetwork\|ModalNetworkBuilder\|NetworkTickReport" /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-multimodal/src/lib.rs
```
Expected: 3 lines — one `pub(crate) mod network`, one `pub use network::{...}`.

`has_connection` and `connections` are methods on `ModalNetwork` — no extra `pub use` needed.

- [ ] **Step 4: Commit**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm-multimodal/src/network.rs \
  crates/sokm-multimodal/src/lib.rs \
  crates/sokm-multimodal/examples/modal_network.rs \
  CHANGELOG.md
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit -m "feat(sokm-multimodal): add ModalNetwork + ModalNetworkBuilder (synchronous N-modality network)"
```

---

## Self-Review

**Spec coverage:**
- [x] `ModalNetwork` with `Vec<Box<dyn Modality>>` + `HashMap<(usize,usize), CrossEdgeStore>` (Task 3)
- [x] `add_modality` returns sequential index (Task 3)
- [x] `connect(src, dst)` — bounds check + duplicate guard (Task 3)
- [x] Two-phase tick: modalities first, cross-strengthen after (Task 3)
- [x] `compact(idx)` reindexes all cross edges referencing `idx` (Task 3)
- [x] `recall` pure, sorts descending (Task 3)
- [x] `recall_path` multi-hop, panics on path < 2, returns empty on missing edge (Task 3)
- [x] `ModalNetworkBuilder` with `restore_cross` bounds check (Task 3)
- [x] `NetworkTickReport` `#[non_exhaustive]` (Task 3)
- [x] `has_connection(src, dst) -> bool` — distinguishes registered-but-empty from absent (Task 3)
- [x] `connections() -> impl Iterator<Item=(usize,usize)>` — topology enumeration for debug/serialization (Task 3)
- [x] `event_time` src-anchor documented in comment at strengthen call (Task 3)
- [x] `recall_path` cyclic-path behavior documented in doc comment (Task 3)
- [x] 16 tests covering all public methods including panic cases (Task 2)
- [x] Example with 3-modality star topology (Task 4)
- [x] CHANGELOG entry (Task 5)
- [x] No new crate — lives in `sokm-multimodal` (design decision)

**Not in this plan:**
- Async extension (`ModalActivationState`, window W, `tick_modality`) — Step 3 in roadmap, depends on this
- Decision doc — add after merge alongside CHANGELOG update, same pattern as `modal-input-event-time`
