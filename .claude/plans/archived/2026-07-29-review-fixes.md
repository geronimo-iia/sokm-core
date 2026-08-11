# Review Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix 7 code-review findings in sokm-core — 1 silent-corruption bug, 4 defensive panics/assertions, 2 NaN guards.

**Architecture:** Each task is a standalone fix with its own test. Tasks are sequenced from most severe to least. Each compiles and passes tests independently before proceeding.

**Tech Stack:** Rust 1.95, sokm workspace, cargo test

---

## Task 1: stm.rs — assert centroid dimension matches input

**Finding:** `blend_output` silently zero-pads mean_centroid when `centroid.len() < x.len()`. Dimension mismatch masks data corruption.

**Files:**
- Modify: `crates/sokm-kernel/src/stm.rs:72-90`

- [ ] **Step 1: Write the failing test**

Add to `stm.rs` `#[cfg(test)]` block:

```rust
#[test]
#[should_panic(expected = "centroid dimension")]
fn blend_output_panics_on_dim_mismatch() {
    let mut store = AosKernelStore::new();
    store.push(&[1.0, 2.0], 1.0, Some(0)); // dim=2
    let mut s = Stm::new(4);
    s.update(0, &store);
    s.blend_output(&[1.0, 2.0, 3.0], &store, 0.7); // dim=3 → panic
}
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cargo test -p sokm-kernel stm::tests::blend_output_panics_on_dim_mismatch
```
Expected: FAIL — no panic raised, test fails because `#[should_panic]` expectation not met.

- [ ] **Step 3: Add assertion in blend_output**

In `crates/sokm-kernel/src/stm.rs`, inside `blend_output`, after `let dim = x.len();`:

```rust
for &idx in &self.indices {
    let c_len = store.centroid(idx).len();
    assert_eq!(
        c_len, dim,
        "centroid dimension mismatch: centroid[{idx}].len()={c_len}, x.len()={dim}"
    );
}
```

- [ ] **Step 4: Run all stm tests**

```bash
cargo test -p sokm-kernel stm
```
Expected: all pass including the new one.

- [ ] **Step 5: Commit**

```bash
git add crates/sokm-kernel/src/stm.rs
git commit -m "fix(stm): assert centroid dim matches input in blend_output"
```

---

## Task 2: sparse.rs — add debug_assert for CSR+pending exclusivity invariant

**Finding:** `get_weight` sums `csr + pending`. Struct-level invariant doc already added to `SparseEdgeStore`. Still missing: `debug_assert` in `get_weight` and a test that exercises both paths.

**Files:**
- Modify: `crates/sokm/src/sparse.rs:231-236`

- [ ] **Step 1: Write a test that exercises both CSR and pending paths on different keys**

The test must create a state where one edge lives in CSR and a different edge lives in pending simultaneously — confirming the invariant holds structurally (no key appears in both) and that `get_weight` returns correct values for each.

Add to `sparse.rs` test block:

```rust
#[test]
fn get_weight_csr_and_pending_are_disjoint_per_key() {
    let mut s = SparseEdgeStore::new(4);

    // Edge (0,1): put into CSR via set_weight + compact
    s.set_weight(0, 1, 0.5);
    s.compact(); // flushes any pending state; (0,1) is now in csr_index

    // Edge (2,3): new key, not in csr_index — apply_increments routes to pending
    s.apply_increments(&[(2usize, 3, 0.3)]);
    assert_eq!(s.pending_count(), 1); // (2,3) is in pending

    // (0,1) also gets an increment — routes to CSR (key exists in csr_index)
    s.apply_increments(&[(0usize, 1, 0.1)]);
    assert_eq!(s.pending_count(), 1); // still only (2,3) in pending

    // get_weight reads from the correct path for each
    assert!((s.get_weight(0, 1) - 0.6).abs() < 1e-10); // CSR: 0.5 + 0.1
    assert!((s.get_weight(2, 3) - 0.3).abs() < 1e-10); // pending: 0.3
    // debug_assert in get_weight must not fire for either key
}
```

- [ ] **Step 2: Run test**

```bash
cargo test -p sokm sparse::tests::get_weight_csr_and_pending_are_disjoint_per_key
```
Expected: PASS (invariant already holds structurally).

- [ ] **Step 3: Add debug_assert and invariant comment to get_weight**

```rust
fn get_weight(&self, a: usize, b: usize) -> f64 {
    let key = canonical(a, b);
    let csr = self.csr_weight(key);
    let pending = self.pending.get(&key).copied().unwrap_or(0.0);
    // Invariant: a key is never non-zero in both CSR and pending simultaneously.
    // apply_increments routes to CSR when the key exists in csr_index, pending otherwise.
    // compact() merges pending into CSR and clears pending. set_weight clears pending for the key.
    debug_assert!(
        csr == 0.0 || pending == 0.0,
        "get_weight: key {key:?} non-zero in both CSR ({csr}) and pending ({pending})"
    );
    if pending > 0.0 { csr + pending } else { csr }
}
```

- [ ] **Step 4: Run all sparse tests**

```bash
cargo test -p sokm sparse
```
Expected: all pass, debug_assert does not fire.

- [ ] **Step 5: Commit**

```bash
git add crates/sokm/src/sparse.rs
git commit -m "fix(sparse): add debug_assert and test for CSR+pending exclusivity invariant"
```

---

## Task 3: growth.rs — guard NaN in compute_scores

**Finding:** `max_activation` uses `fold(0.0, f64::max)` which silently returns 0.0 when all scores are NaN. NaN in input `x` propagates through `gaussian` and masks data corruption as "no kernel excited → grow".

**Files:**
- Modify: `crates/sokm-kernel/src/growth.rs`

- [ ] **Step 1: Write test that confirms the assert fires in debug**

```rust
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "non-finite")]
fn compute_scores_panics_on_nan_input() {
    let mut store = AosKernelStore::new();
    store.push(&[1.0, 2.0], 1.0, Some(0));
    compute_scores(&store, &[f64::NAN, 1.0]);
}
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cargo test -p sokm-kernel growth::tests::compute_scores_panics_on_nan_input
```
Expected: FAIL — no panic raised.

- [ ] **Step 3: Add debug_assert in compute_scores**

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

- [ ] **Step 4: Run all growth tests**

```bash
cargo test -p sokm-kernel growth
```
Expected: all pass including the new one.

- [ ] **Step 5: Commit**

```bash
git add crates/sokm-kernel/src/growth.rs
git commit -m "fix(growth): debug_assert finite inputs in compute_scores"
```

---

## Task 4: query.rs — debug_assert on edge/kernel store desync

**Finding:** In `best_match`, when `propagate` returns an `idx >= store.len()`, the write to `prop[idx]` is silently skipped. This masks a kernel/edge store desync — the edge store references a kernel that no longer exists.

**Files:**
- Modify: `crates/sokm-kernel/src/query.rs:29-33`

- [ ] **Step 1: Write test confirming normal operation (no desync path)**

```rust
#[test]
fn best_match_returns_none_on_empty_store() {
    let store = AosKernelStore::new();
    let edges: HashEdgeStore<usize> = HashEdgeStore::new();
    let cfg_sokm = SokmConfig::default();
    let cfg_kernel = KernelConfig::default();
    assert!(best_match(&store, &edges, &[1.0], &cfg_sokm, &cfg_kernel).is_none());
}
```

- [ ] **Step 2: Run test**

```bash
cargo test -p sokm-kernel query::tests::best_match_returns_none_on_empty_store
```
Expected: PASS.

- [ ] **Step 3: Replace silent skip with debug_assert**

```rust
for (idx, score) in spread {
    debug_assert!(
        idx < prop.len(),
        "best_match: edge references kernel idx={idx} outside store (len={})",
        prop.len()
    );
    if idx < prop.len() {
        prop[idx] += score;
    }
}
```

- [ ] **Step 4: Run all query tests**

```bash
cargo test -p sokm-kernel query
```
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add crates/sokm-kernel/src/query.rs
git commit -m "fix(query): debug_assert on edge/kernel store desync in best_match"
```

---

## Task 5: ops.rs — document p1 boundary semantics

**Finding:** p1 `INVARIANT` doc already added to `prune()` in `ops.rs`. Still missing: inline `// > p1` comment at the condition in `store.rs` and `sparse.rs` implementations.

**Files:**
- Modify: `crates/sokm/src/store.rs` — `prune_inactive` impl line 114
- Modify: `crates/sokm/src/sparse.rs` — `prune_inactive` impl lines 317 and 331

- [ ] **Step 1: Add inline comment at the `> p1` condition in store.rs**

At `store.rs:114`, append the comment:

```rust
current_tick.saturating_sub(last) > p1 // > not >=: survives p1-th inactive tick [Hoya §4]
```

- [ ] **Step 2: Add inline comment at the `> p1` conditions in sparse.rs**

At `sparse.rs:317` and `sparse.rs:331`, append:

```rust
// > not >=: survives p1-th inactive tick [Hoya §4]
```

- [ ] **Step 3: Run tests (no behaviour change)**

```bash
cargo test -p sokm
```
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add crates/sokm/src/store.rs crates/sokm/src/sparse.rs
git commit -m "docs(prune): add inline p1 boundary comment in store and sparse impls"
```

---

## Task 6: graph.rs — rename propagate_soft local variable

**Finding:** In `propagate_soft`, the local `activated` variable is built from `enumerate()` over `compute_scores()` — index is always the kernel index. Variable name is ambiguous compared to the outer `direct_activated` in `tick`. Rename to make the index source explicit.

**Files:**
- Modify: `crates/sokm-kernel/src/graph.rs:510-517`

- [ ] **Step 1: Rename (no behaviour change)**

```rust
pub fn propagate_soft(&self, x: &[f64], sokm_cfg: &SokmConfig) -> Vec<(usize, f64)> {
    // enumerate() index == kernel store index — compute_scores() preserves store order
    let kernel_activations: Vec<(usize, f64)> = compute_scores(&self.kernels, x)
        .into_iter()
        .enumerate()
        .filter(|&(_, s)| s > 0.0)
        .collect();
    sokm::propagate_soft(&self.edges, &kernel_activations, sokm_cfg)
}
```

- [ ] **Step 2: Run tests**

```bash
cargo test -p sokm-kernel
```
Expected: all pass.

- [ ] **Step 3: Commit**

```bash
git add crates/sokm-kernel/src/graph.rs
git commit -m "refactor(graph): rename propagate_soft local var to kernel_activations"
```

---

## Task 7: ops.rs — document top_n NaN precondition

**Finding:** `top_n` uses `partial_cmp(...).unwrap_or(Equal)` — NaN inputs sort non-deterministically. No fix to behaviour needed, but the precondition is undocumented and the existing test misleadingly implies NaN is a supported input.

**Files:**
- Modify: `crates/sokm/src/ops.rs:163-169`

- [ ] **Step 1: Add precondition doc and debug_assert**

```rust
/// Return top `n` nodes by activation score, sorted descending.
///
/// # Preconditions
/// All scores must be finite. NaN inputs violate this contract and produce
/// non-deterministic ordering (`partial_cmp` treats NaN as `Equal`).
pub fn top_n<K: Copy>(activated: &[(K, f64)], n: usize) -> Vec<(K, f64)> {
    debug_assert!(
        activated.iter().all(|(_, s)| s.is_finite()),
        "top_n: non-finite score in input"
    );
    let mut sorted = activated.to_vec();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    sorted.truncate(n);
    sorted
}
```

- [ ] **Step 2: Update the existing NaN test to guard on debug_assertions**

```rust
#[test]
fn top_n_nan_input_no_panic() {
    // NaN violates the precondition. In debug builds the debug_assert fires.
    // This test only runs in release to confirm no UB (sort, truncate still terminate).
    #[cfg(not(debug_assertions))]
    {
        let activated = vec![(0u32, f64::NAN), (1, 0.5), (2, 0.9)];
        let top = top_n(&activated, 3);
        assert_eq!(top.len(), 3);
    }
}
```

- [ ] **Step 3: Run tests**

```bash
cargo test -p sokm ops
```
Expected: all pass (NaN test body skipped in debug, no debug_assert fires on valid inputs).

- [ ] **Step 4: Commit**

```bash
git add crates/sokm/src/ops.rs
git commit -m "docs(ops): document top_n NaN precondition, add debug_assert"
```