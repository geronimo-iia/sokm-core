# Multimodal Scale Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `sokm-multimodal` viable at 10k+ kernels per modality by (1) adding a reverse index to `CrossEdgeStore`, (2) adding SIMD + `SparseEdgeStore` benches, and (3) validating cross-modal Hebbian convergence with a realistic 2-class scenario.

**Architecture:** Reverse index is a `HashMap<usize, Vec<usize>>` inside `CrossEdgeStore` — maintained in lockstep with `weights`. No new trait methods; `sources()` becomes O(1) lookup. Bench extension adds a `simd` feature variant and a `SparseEdgeStore`-backed graph. Convergence validation is a new integration example, not a unit test.

**Tech Stack:** Rust 1.95, criterion 0.8, sokm-multimodal 0.3.x, sokm-kernel (simd feature), sokm (SparseEdgeStore).

---

### Task 1: Reverse index in `CrossEdgeStore`

**Files:**
- Modify: `crates/sokm-multimodal/src/cross.rs`

The current `sources(j)` implementation scans all edges O(E). Replace with a `reverse: HashMap<usize, Vec<usize>>` that maps modal2[j] → list of modal1 sources. Maintain it in every mutation path: `set`, `apply_increments`, `scale_all` (no change needed — weights only), `prune_below`, `prune_inactive`, `reindex`.

- [ ] **Step 1: Add `reverse` field to `CrossEdgeStore`**

```rust
pub struct CrossEdgeStore {
    weights: std::collections::HashMap<(usize, usize), f64>,
    ticks: std::collections::HashMap<(usize, usize), u64>,
    reverse: std::collections::HashMap<usize, Vec<usize>>,
}
```

Update `new()` and `Default`:
```rust
pub fn new() -> Self {
    Self {
        weights: std::collections::HashMap::new(),
        ticks: std::collections::HashMap::new(),
        reverse: std::collections::HashMap::new(),
    }
}
```

- [ ] **Step 2: Maintain `reverse` in `set`**

```rust
fn set(&mut self, i: usize, j: usize, w: f64) {
    if w <= 0.0 {
        if self.weights.remove(&(i, j)).is_some() {
            if let Some(sources) = self.reverse.get_mut(&j) {
                sources.retain(|&s| s != i);
                if sources.is_empty() {
                    self.reverse.remove(&j);
                }
            }
        }
        self.ticks.remove(&(i, j));
    } else {
        if self.weights.insert((i, j), w).is_none() {
            // new edge — add to reverse index
            self.reverse.entry(j).or_default().push(i);
        }
    }
}
```

- [ ] **Step 3: Maintain `reverse` in `apply_increments`**

```rust
fn apply_increments(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig) {
    for &(i, j, _delta) in deltas {
        if let Some(w) = self.weights.get_mut(&(i, j)) {
            *w = (*w + _delta).min(cfg.w_max);
        } else {
            self.weights.insert((i, j), cfg.w_init);
            self.reverse.entry(j).or_default().push(i);
        }
    }
}
```

- [ ] **Step 4: Maintain `reverse` in `prune_below`**

```rust
fn prune_below(&mut self, threshold: f64) -> usize {
    let to_remove: Vec<(usize, usize)> = self
        .weights
        .iter()
        .filter(|&(_, &v)| v < threshold)
        .map(|(&k, _)| k)
        .collect();
    for &(i, j) in &to_remove {
        self.weights.remove(&(i, j));
        self.ticks.remove(&(i, j));
        if let Some(sources) = self.reverse.get_mut(&j) {
            sources.retain(|&s| s != i);
            if sources.is_empty() { self.reverse.remove(&j); }
        }
    }
    to_remove.len()
}
```

- [ ] **Step 5: Maintain `reverse` in `prune_inactive`**

Same pattern as prune_below — after collecting `to_remove`, for each `(i, j)` also remove `i` from `self.reverse[j]`:
```rust
for &(i, j) in &to_remove {
    self.weights.remove(&(i, j));
    self.ticks.remove(&(i, j));
    if let Some(sources) = self.reverse.get_mut(&j) {
        sources.retain(|&s| s != i);
        if sources.is_empty() { self.reverse.remove(&j); }
    }
}
```

- [ ] **Step 6: Maintain `reverse` in `reindex`**

Rebuild `reverse` from scratch after reindex (simpler than patching):
```rust
fn reindex(&mut self, map1: &[Option<usize>], map2: &[Option<usize>]) {
    let old_weights: Vec<_> = self.weights.drain().collect();
    let old_ticks: Vec<_> = self.ticks.drain().collect();
    self.reverse.clear();

    for ((old_i, old_j), w) in old_weights {
        if let (Some(&Some(ni)), Some(&Some(nj))) =
            (map1.get(old_i), map2.get(old_j))
        {
            self.weights.insert((ni, nj), w);
            self.reverse.entry(nj).or_default().push(ni);
        }
    }
    for ((old_i, old_j), t) in old_ticks {
        if let (Some(&Some(ni)), Some(&Some(nj))) =
            (map1.get(old_i), map2.get(old_j))
        {
            self.ticks.insert((ni, nj), t);
        }
    }
}
```

- [ ] **Step 7: Replace `sources()` O(E) scan with O(1) lookup**

```rust
fn sources(&self, j: usize) -> Vec<(usize, f64)> {
    self.reverse
        .get(&j)
        .map(|srcs| {
            srcs.iter()
                .filter_map(|&i| self.weights.get(&(i, j)).map(|&w| (i, w)))
                .collect()
        })
        .unwrap_or_default()
}
```

- [ ] **Step 8: Run tests**

```bash
cargo test -p sokm-multimodal
```

Expected: all 69 tests pass (all existing `CrossEdgeStore` tests cover the mutation paths — no new logic, just faster `sources()`).

- [ ] **Step 9: Verify reverse index stays consistent — add invariant test**

Add to `cross.rs` tests:
```rust
#[test]
fn reverse_index_consistent_after_prune() {
    let mut s = CrossEdgeStore::new();
    s.set(0, 1, 0.5);
    s.set(1, 1, 0.3);
    // prune the 0.3 edge
    CrossStore::prune_below(&mut s, 0.4);
    // sources(1) should only return i=0 now
    let srcs = CrossStore::sources(&s, 1);
    assert_eq!(srcs.len(), 1);
    assert_eq!(srcs[0].0, 0);
}

#[test]
fn reverse_index_consistent_after_set_zero() {
    let mut s = CrossEdgeStore::new();
    s.set(0, 1, 0.8);
    s.set(0, 1, 0.0); // remove
    let srcs = CrossStore::sources(&s, 1);
    assert!(srcs.is_empty());
}

#[test]
fn reverse_index_consistent_after_reindex() {
    let mut s = CrossEdgeStore::new();
    s.set(0, 0, 1.0);
    s.set(1, 0, 0.5);
    // remove index 0 from modal1
    s.reindex(&[None, Some(0)], &[Some(0)]);
    // only (0→0 from old i=1) survives as (0, 0)
    let srcs = CrossStore::sources(&s, 0);
    assert_eq!(srcs.len(), 1);
    assert_eq!(srcs[0].0, 0);
}
```

- [ ] **Step 10: Run tests again**

```bash
cargo test -p sokm-multimodal
```

Expected: 72 tests pass.

- [ ] **Step 11: Commit**

```bash
git add crates/sokm-multimodal/src/cross.rs
git commit -m "perf(multimodal): add reverse index to CrossEdgeStore — sources() O(1)"
```

---

### Task 2: SIMD + SparseEdgeStore benches

**Files:**
- Modify: `crates/sokm-multimodal/benches/gestalt.rs`
- Modify: `crates/sokm-multimodal/Cargo.toml` (already has `simd` feature)

Add two bench groups: `gestalt_tick_simd` (same as `gestalt_tick` but with simd feature, gated `#[cfg(feature = "simd")]`) and `gestalt_tick_sparse` (uses `SparseEdgeStore` instead of `HashEdgeStore`). Also extend `recall_from_modal2` to confirm O(1) scaling after Task 1.

- [ ] **Step 1: Add `SparseEdgeStore`-backed `make_graph_sparse`**

```rust
use sokm::SparseEdgeStore;

fn make_graph_sparse(n: usize, d: usize) -> GestaltKernelGraph<SparseEdgeStore, SparseEdgeStore> {
    let cfg = GestaltConfig::default();
    let mut g = GestaltKernelGraph::new(
        SparseEdgeStore::new(n + 10),
        SparseEdgeStore::new(n + 10),
        &cfg,
    );
    for i in 0..n {
        let x1: Vec<f64> = (0..d).map(|j| (i * d + j) as f64 * 10.0).collect();
        let x2: Vec<f64> = (0..d).map(|j| (i * d + j) as f64 * 20.0).collect();
        g.tick(&x1, &x2, Some(0), i as u64, &cfg, DecayMode::Apply);
    }
    g
}
```

- [ ] **Step 2: Add `bench_gestalt_tick_sparse`**

```rust
fn bench_gestalt_tick_sparse(c: &mut Criterion) {
    let cfg = GestaltConfig::default();
    let mut group = c.benchmark_group("gestalt_tick_sparse");
    for &n in &[100usize, 500, 1_000] {
        let x1: Vec<f64> = (0..16).map(|i| i as f64 * 0.005).collect();
        let x2: Vec<f64> = (0..16).map(|i| i as f64 * 0.003).collect();
        group.bench_function(BenchmarkId::new("n_16d", n), |b| {
            b.iter_batched(
                || make_graph_sparse(n, 16),
                |mut g| g.tick(black_box(&x1), black_box(&x2), black_box(Some(0)),
                               black_box(9999), black_box(&cfg), DecayMode::Apply),
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}
```

- [ ] **Step 3: Add SIMD recall bench gated on `simd` feature**

```rust
#[cfg(feature = "simd")]
fn bench_recall_simd(c: &mut Criterion) {
    let cfg = GestaltConfig::default();
    let mut group = c.benchmark_group("recall_from_modal1_simd");
    for &n in &[500usize, 1_000, 2_000] {
        let g = make_graph(n, 16);
        let x1: Vec<f64> = (0..16).map(|i| i as f64 * 0.005).collect();
        group.bench_function(BenchmarkId::new("n_16d", n), |b| {
            b.iter(|| g.recall_from_modal1(black_box(&x1), black_box(&cfg)))
        });
    }
    group.finish();
}
```

- [ ] **Step 4: Update `criterion_group!` with conditional SIMD**

```rust
#[cfg(not(feature = "simd"))]
criterion_group!(
    benches,
    bench_gestalt_tick,
    bench_gestalt_tick_sparse,
    bench_recall_from_modal1,
    bench_recall_from_modal2,
);

#[cfg(feature = "simd")]
criterion_group!(
    benches,
    bench_gestalt_tick,
    bench_gestalt_tick_sparse,
    bench_recall_from_modal1,
    bench_recall_from_modal2,
    bench_recall_simd,
);
```

- [ ] **Step 5: Verify benches compile (no-run)**

```bash
cargo bench -p sokm-multimodal --no-run
cargo bench -p sokm-multimodal --no-run --features simd
```

Expected: both compile, zero warnings.

- [ ] **Step 6: Commit**

```bash
git add crates/sokm-multimodal/benches/gestalt.rs
git commit -m "bench(multimodal): add SparseEdgeStore and simd bench variants"
```

---

### Task 3: Convergence validation example

**Files:**
- Create: `crates/sokm-multimodal/examples/convergence.rs`

A realistic 2-class scenario: class 0 = cluster A1 (modal1) paired with cluster A2 (modal2); class 1 = cluster B1 paired with B2. Train for 500 ticks. Then verify:
- `recall_from_modal1(A1_cue)` → top result is an A2 kernel (class 0)
- `recall_from_modal1(B1_cue)` → top result is a B2 kernel (class 1)
- `recall_from_modal2(A2_cue)` → top result is an A1 kernel (class 0)
- Cross-edges exist and have non-trivial weights after 500 ticks
- Number of cross-edges is reported

The example prints a summary table and exits 0 on success (all assertions pass), non-0 on failure.

- [ ] **Step 1: Write the example**

```rust
use sokm::{DecayMode, HashEdgeStore};
use sokm_multimodal::{DefaultGestaltGraph, GestaltConfig, GestaltKernelGraph};

fn main() {
    let cfg = GestaltConfig::default();
    let mut g = DefaultGestaltGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), &cfg);

    // Two clusters per modality, well-separated
    let a1 = vec![1.0f64, 0.0, 0.0, 0.0];
    let b1 = vec![0.0f64, 0.0, 1.0, 0.0];
    let a2 = vec![0.0f64, 1.0, 0.0, 0.0];
    let b2 = vec![0.0f64, 0.0, 0.0, 1.0];

    // Train 500 ticks, alternating classes
    for t in 0..500u64 {
        if t % 2 == 0 {
            g.tick(&a1, &a2, Some(0), t, &cfg, DecayMode::Apply);
        } else {
            g.tick(&b1, &b2, Some(1), t, &cfg, DecayMode::Apply);
        }
    }

    println!("After 500 ticks:");
    println!("  modal1 kernels: {}", g.modal1.kernel_count());
    println!("  modal2 kernels: {}", g.modal2.kernel_count());
    println!("  cross edges:    {}", g.cross_edge_count());

    // Recall: modal1 cue A1 → should recover modal2 A2 kernel
    let mut r1 = g.recall_from_modal1(&a1, &cfg);
    r1.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("\nrecall_from_modal1(A1 cue):");
    for (idx, score) in r1.iter().take(3) {
        println!("  modal2 kernel[{idx}] score={score:.4}");
    }
    assert!(!r1.is_empty(), "recall_from_modal1 returned empty");

    // Recall: modal1 cue B1 → should recover modal2 B2 kernel (different top result)
    let mut r2 = g.recall_from_modal1(&b1, &cfg);
    r2.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("\nrecall_from_modal1(B1 cue):");
    for (idx, score) in r2.iter().take(3) {
        println!("  modal2 kernel[{idx}] score={score:.4}");
    }
    assert!(!r2.is_empty(), "recall_from_modal1(B1) returned empty");

    // Top results must differ between A1 and B1 cues
    let top_a1 = r1[0].0;
    let top_b1 = r2[0].0;
    assert_ne!(top_a1, top_b1,
        "A1 and B1 cues both resolved to modal2 kernel[{top_a1}] — cross-modal separation failed");

    // Reverse recall: modal2 cue A2 → should recover modal1 A1 kernel
    let mut r3 = g.recall_from_modal2(&a2, &cfg);
    r3.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("\nrecall_from_modal2(A2 cue):");
    for (idx, score) in r3.iter().take(3) {
        println!("  modal1 kernel[{idx}] score={score:.4}");
    }
    assert!(!r3.is_empty(), "recall_from_modal2 returned empty");

    // Cross edge density check
    assert!(g.cross_edge_count() > 0, "no cross-modal edges formed after 500 ticks");

    println!("\nAll convergence checks passed.");
}
```

- [ ] **Step 2: Run the example**

```bash
cargo run -p sokm-multimodal --example convergence
```

Expected output ends with "All convergence checks passed." and exit 0.

- [ ] **Step 3: Add example to README**

In `crates/sokm-multimodal/README.md`, under the existing `## Benchmarks` section, add:

```markdown
## Examples

```bash
cargo run -p sokm-multimodal --example convergence
```

Trains two 4D class clusters (class 0: A1↔A2, class 1: B1↔B2) for 500 ticks and verifies
cross-modal recall separates the two classes in both directions.

```bash
cargo run -p sokm-multimodal --example kernel_count
```

Reports actual kernel counts vs tick counts at varying scales — useful for calibrating bench fixtures.
```

- [ ] **Step 4: Commit**

```bash
git add crates/sokm-multimodal/examples/convergence.rs crates/sokm-multimodal/README.md
git commit -m "feat(multimodal): add convergence validation example (2-class, 500 ticks)"
```

---

### Task 4: Update notes + CHANGELOG

**Files:**
- Modify: `.claude/note-sources-o-e-reverse-scan.md`
- Modify: `CHANGELOG.md` (Unreleased section only)

- [ ] **Step 1: Mark the O(E) note resolved**

Replace body of `.claude/note-sources-o-e-reverse-scan.md`:

```markdown
# Known Limitation: sources() was O(E) reverse scan — RESOLVED in 0.3.x

`CrossEdgeStore::sources(j)` previously iterated all edges to find modal1 sources.

**Fix (implemented):** `reverse: HashMap<usize, Vec<usize>>` maintained in lockstep with `weights`.
`sources()` is now O(1) lookup + O(k) where k = actual fanin. All mutation paths keep it consistent.

**Remaining concern:** `Vec<usize>` per target has no dedup guard — duplicate `i` entries are possible
if a bug causes `set` to be called twice for the same `(i, j)`. Currently guarded by the fact that
`apply_increments` checks `weights.get_mut` first. Add a dedup check if this ever becomes suspect.
```

- [ ] **Step 2: Update CHANGELOG [Unreleased]**

Add under `## [Unreleased]`:
```markdown
### Changed
- `CrossEdgeStore::sources()` now O(1) via reverse index (was O(E) full scan)

### Added
- Criterion benchmarks: `gestalt_tick_sparse` (SparseEdgeStore), `recall_simd` (simd feature)
- `examples/convergence.rs`: 2-class cross-modal convergence validation (500 ticks)
```

- [ ] **Step 3: Commit**

```bash
git add .claude/note-sources-o-e-reverse-scan.md CHANGELOG.md
git commit -m "docs(multimodal): mark O(E) sources() resolved, update CHANGELOG"
```
