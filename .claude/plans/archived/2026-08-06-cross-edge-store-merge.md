# CrossEdgeStore Three-HashMap Merge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Merge `CrossEdgeStore.weights` and `CrossEdgeStore.ticks` into a single `edges: HashMap<(usize,usize),(f64,u64)>`, halving HashMap overhead on every edge operation on the training path.

**Architecture:** Single-file change to `crates/sokm-multimodal/src/cross.rs`. The `CrossStore` trait interface is unchanged — callers see no API difference. `reverse` stays separate (different key type, different access pattern). Serde representation breaks but 0.4.0 already has serde-breaking changes; a migration note in CHANGELOG is required.

**Tech Stack:** Rust, `std::collections::HashMap`, Criterion (benchmarks).

---

### Task 1: Create branch and capture baseline benchmark

**Files:**
- No file changes

- [ ] **Step 1: Create branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout -b refactor/cross-edge-store-merge
```

- [ ] **Step 2: Run baseline gestalt_tick bench**

```bash
cargo bench --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml \
  --bench gestalt -- gestalt_tick 2>&1 | tee /tmp/bench_before.txt
```

Record the `gestalt_tick` group numbers — they will be compared after the refactor.

---

### Task 2: Refactor `CrossEdgeStore`

**Files:**
- Modify: `crates/sokm-multimodal/src/cross.rs`

Replace the entire `CrossEdgeStore` struct definition and its `impl CrossStore` block. The `CrossStore` trait, the free functions (`cross_propagate_soft`, `cross_propagate_soft_reverse`, `cross_strengthen_deltas`), and the test module are **unchanged**.

- [ ] **Step 1: Replace struct definition and `new()`**

Old:
```rust
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrossEdgeStore {
    weights: std::collections::HashMap<(usize, usize), f64>,
    ticks: std::collections::HashMap<(usize, usize), u64>,
    reverse: std::collections::HashMap<usize, Vec<usize>>,
}

impl CrossEdgeStore {
    pub fn new() -> Self {
        Self {
            weights: std::collections::HashMap::new(),
            ticks: std::collections::HashMap::new(),
            reverse: std::collections::HashMap::new(),
        }
    }
```

New:
```rust
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrossEdgeStore {
    edges: std::collections::HashMap<(usize, usize), (f64, u64)>,
    reverse: std::collections::HashMap<usize, Vec<usize>>,
}

impl CrossEdgeStore {
    pub fn new() -> Self {
        Self {
            edges: std::collections::HashMap::new(),
            reverse: std::collections::HashMap::new(),
        }
    }
```

- [ ] **Step 2: Replace `get` impl**

Old:
```rust
    fn get(&self, i: usize, j: usize) -> f64 {
        self.weights.get(&(i, j)).copied().unwrap_or(0.0)
    }
```

New:
```rust
    fn get(&self, i: usize, j: usize) -> f64 {
        self.edges.get(&(i, j)).map_or(0.0, |e| e.0)
    }
```

- [ ] **Step 3: Replace `set` impl**

Old:
```rust
    fn set(&mut self, i: usize, j: usize, w: f64) {
        if w <= 0.0 {
            if self.weights.remove(&(i, j)).is_some()
                && let Some(sources) = self.reverse.get_mut(&j)
            {
                sources.retain(|&s| s != i);
                if sources.is_empty() {
                    self.reverse.remove(&j);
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

New:
```rust
    fn set(&mut self, i: usize, j: usize, w: f64) {
        if w <= 0.0 {
            if self.edges.remove(&(i, j)).is_some()
                && let Some(sources) = self.reverse.get_mut(&j)
            {
                sources.retain(|&s| s != i);
                if sources.is_empty() {
                    self.reverse.remove(&j);
                }
            }
        } else {
            // entry API: single lookup. Preserve existing tick on weight update.
            let entry = self.edges.entry((i, j));
            let is_new = matches!(entry, std::collections::hash_map::Entry::Vacant(_));
            entry.and_modify(|e| e.0 = w).or_insert((w, 0));
            if is_new {
                self.reverse.entry(j).or_default().push(i);
            }
        }
    }
```

- [ ] **Step 4: Replace `targets` impl**

Old:
```rust
    fn targets(&self, i: usize) -> Vec<(usize, f64)> {
        self.weights
            .iter()
            .filter(|(key, _)| key.0 == i)
            .map(|(key, &v)| (key.1, v))
            .collect()
    }
```

New:
```rust
    fn targets(&self, i: usize) -> Vec<(usize, f64)> {
        self.edges
            .iter()
            .filter(|(key, _)| key.0 == i)
            .map(|(key, e)| (key.1, e.0))
            .collect()
    }
```

- [ ] **Step 5: Replace `sources` impl**

Old:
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

New:
```rust
    fn sources(&self, j: usize) -> Vec<(usize, f64)> {
        self.reverse
            .get(&j)
            .map(|srcs| {
                srcs.iter()
                    .filter_map(|&i| self.edges.get(&(i, j)).map(|e| (i, e.0)))
                    .collect()
            })
            .unwrap_or_default()
    }
```

- [ ] **Step 6: Replace `touch` impl**

Old:
```rust
    fn touch(&mut self, i: usize, j: usize, tick: u64) {
        // Only touch if the edge actually exists in weights.
        if self.weights.contains_key(&(i, j)) {
            self.ticks.insert((i, j), tick);
        }
    }
```

New:
```rust
    fn touch(&mut self, i: usize, j: usize, tick: u64) {
        if let Some(e) = self.edges.get_mut(&(i, j)) {
            e.1 = tick;
        }
    }
```

- [ ] **Step 7: Replace `last_active` impl**

Old:
```rust
    fn last_active(&self, i: usize, j: usize) -> u64 {
        self.ticks.get(&(i, j)).copied().unwrap_or(0)
    }
```

New:
```rust
    fn last_active(&self, i: usize, j: usize) -> u64 {
        self.edges.get(&(i, j)).map_or(0, |e| e.1)
    }
```

- [ ] **Step 8: Replace `edge_count` impl**

Old:
```rust
    fn edge_count(&self) -> usize {
        self.weights.len()
    }
```

New:
```rust
    fn edge_count(&self) -> usize {
        self.edges.len()
    }
```

- [ ] **Step 9: Replace `scale_all` impl**

Old:
```rust
    fn scale_all(&mut self, factor: f64) {
        for v in self.weights.values_mut() {
            *v *= factor;
        }
    }
```

New:
```rust
    fn scale_all(&mut self, factor: f64) {
        for e in self.edges.values_mut() {
            e.0 *= factor;
        }
    }
```

- [ ] **Step 10: Replace `apply_increments` impl**

Old:
```rust
    fn apply_increments(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig) {
        for &(i, j, _delta) in deltas {
            if let Some(w) = self.weights.get_mut(&(i, j)) {
                let new_w = (*w + _delta).min(cfg.w_max);
                *w = new_w;
            } else {
                self.weights.insert((i, j), cfg.w_init);
                self.reverse.entry(j).or_default().push(i);
            }
        }
    }
```

New:
```rust
    fn apply_increments(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig) {
        for &(i, j, _delta) in deltas {
            if let Some(e) = self.edges.get_mut(&(i, j)) {
                e.0 = (e.0 + _delta).min(cfg.w_max);
            } else {
                self.edges.insert((i, j), (cfg.w_init, 0));
                self.reverse.entry(j).or_default().push(i);
            }
        }
    }
```

- [ ] **Step 11: Replace `prune_below` impl**

Old:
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
                if sources.is_empty() {
                    self.reverse.remove(&j);
                }
            }
        }
        to_remove.len()
    }
```

New:
```rust
    fn prune_below(&mut self, threshold: f64) -> usize {
        let to_remove: Vec<(usize, usize)> = self
            .edges
            .iter()
            .filter(|(_, e)| e.0 < threshold)
            .map(|(&k, _)| k)
            .collect();
        for &(i, j) in &to_remove {
            self.edges.remove(&(i, j));
            if let Some(sources) = self.reverse.get_mut(&j) {
                sources.retain(|&s| s != i);
                if sources.is_empty() {
                    self.reverse.remove(&j);
                }
            }
        }
        to_remove.len()
    }
```

- [ ] **Step 12: Replace `prune_inactive` impl**

Old:
```rust
    fn prune_inactive(&mut self, current_tick: u64, p1: u64) -> usize {
        let to_remove: Vec<(usize, usize)> = self
            .weights
            .keys()
            .filter(|k| {
                let last = self.ticks.get(k).copied().unwrap_or(0);
                current_tick.saturating_sub(last) > p1
            })
            .copied()
            .collect();
        let count = to_remove.len();
        for &(i, j) in &to_remove {
            self.weights.remove(&(i, j));
            self.ticks.remove(&(i, j));
            if let Some(sources) = self.reverse.get_mut(&j) {
                sources.retain(|&s| s != i);
                if sources.is_empty() {
                    self.reverse.remove(&j);
                }
            }
        }
        count
    }
```

New:
```rust
    fn prune_inactive(&mut self, current_tick: u64, p1: u64) -> usize {
        let to_remove: Vec<(usize, usize)> = self
            .edges
            .iter()
            .filter(|(_, e)| current_tick.saturating_sub(e.1) > p1)
            .map(|(&k, _)| k)
            .collect();
        let count = to_remove.len();
        for &(i, j) in &to_remove {
            self.edges.remove(&(i, j));
            if let Some(sources) = self.reverse.get_mut(&j) {
                sources.retain(|&s| s != i);
                if sources.is_empty() {
                    self.reverse.remove(&j);
                }
            }
        }
        count
    }
```

- [ ] **Step 13: Replace `reindex` impl**

Old:
```rust
    fn reindex(&mut self, map1: &[Option<usize>], map2: &[Option<usize>]) {
        let old_weights: Vec<_> = self.weights.drain().collect();
        let old_ticks: Vec<_> = self.ticks.drain().collect();
        self.reverse.clear();

        for ((old_i, old_j), w) in old_weights {
            let new_i = map1.get(old_i).and_then(|x| *x);
            let new_j = map2.get(old_j).and_then(|x| *x);
            if let (Some(ni), Some(nj)) = (new_i, new_j) {
                self.weights.insert((ni, nj), w);
                self.reverse.entry(nj).or_default().push(ni);
            }
        }

        for ((old_i, old_j), t) in old_ticks {
            let new_i = map1.get(old_i).and_then(|x| *x);
            let new_j = map2.get(old_j).and_then(|x| *x);
            if let (Some(ni), Some(nj)) = (new_i, new_j) {
                self.ticks.insert((ni, nj), t);
            }
        }
    }
```

New:
```rust
    fn reindex(&mut self, map1: &[Option<usize>], map2: &[Option<usize>]) {
        let old_edges: Vec<_> = self.edges.drain().collect();
        self.reverse.clear();
        for ((old_i, old_j), (w, t)) in old_edges {
            let new_i = map1.get(old_i).and_then(|x| *x);
            let new_j = map2.get(old_j).and_then(|x| *x);
            if let (Some(ni), Some(nj)) = (new_i, new_j) {
                self.edges.insert((ni, nj), (w, t));
                self.reverse.entry(nj).or_default().push(ni);
            }
        }
    }
```

- [ ] **Step 14: Build check**

```bash
cargo build --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -p sokm-multimodal
```

Expected: compiles with zero errors.

---

### Task 3: Verify all tests pass

**Files:** No changes

- [ ] **Step 1: Run full workspace tests**

```bash
cargo test --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml --workspace
```

Expected: all tests pass. No test file changes are needed — all tests use the `CrossStore` trait interface, not internal fields.

---

### Task 4: Benchmark comparison

**Files:** No changes

- [ ] **Step 1: Run post-change bench**

```bash
cargo bench --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml \
  --bench gestalt -- gestalt_tick 2>&1 | tee /tmp/bench_after.txt
```

- [ ] **Step 2: Compare**

```bash
grep -E "time:|thrpt:" /tmp/bench_before.txt
grep -E "time:|thrpt:" /tmp/bench_after.txt
```

Manually compare the `gestalt_tick` mean times. Expected: flat or improvement (typically 5–15% on the training path at ≥ 10k edges; negligible at < 1k edges). Do NOT diff the raw files — timing numbers will differ on every line.

---

### Task 5: CHANGELOG + delete improvement doc

**Files:**
- Modify: `CHANGELOG.md`
- Delete: `docs/improvements/cross-edge-store-merge.md`

- [ ] **Step 1: Add breaking change note to CHANGELOG**

In `CHANGELOG.md`, under `## [Unreleased]`, add to the `### Changed` section:

```markdown
- `CrossEdgeStore` internal storage: `weights` + `ticks` fields merged into `edges: HashMap<(usize,usize),(f64,u64)>` — halves HashMap overhead on training path; serde representation is incompatible with 0.3.x serialised data (breaking)
```

- [ ] **Step 2: Delete improvement doc**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core rm docs/improvements/cross-edge-store-merge.md
```

---

### Task 6: Final test, clippy, commit

**Files:** No changes

- [ ] **Step 1: Final test run**

```bash
cargo test --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml --workspace
```

Expected: all pass.

- [ ] **Step 2: Clippy**

```bash
cargo clippy --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml --workspace -- -D warnings
```

Expected: clean.

- [ ] **Step 3: Stage and commit**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm-multimodal/src/cross.rs \
  CHANGELOG.md
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit -m "refactor(multimodal): merge CrossEdgeStore weights+ticks into edges HashMap (serde-breaking)"
```

- [ ] **Step 4: Write status doc**

Write `.claude/plans/2026-08-06-cross-edge-store-merge-status.md` with:
- Tasks completed vs skipped
- Any deviations from plan
- Final test count
- Commit SHA
- Benchmark delta (gestalt_tick before vs after)
