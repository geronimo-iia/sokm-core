# GestaltKernelGraph Field Encapsulation

> **For agentic workers:** Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Make `modal1`, `modal2`, `cross` non-public on `GestaltKernelGraph`; expose read-only accessors; add `compact_with_map`; eliminate the duplicated compact sequence in `ConfiguredGestaltModality`.

**Architecture:** Change field visibility to `pub(crate)`, add `&self` accessors as the migration path, add `compact_with_map` so `ConfiguredGestaltModality::compact` can delegate instead of reimplementing. Three test sites that call `g.cross.set()` get a `#[cfg(test)]` accessor. All external callers are compile-guided.

**Branch:** `refactor/gestalt-encapsulation`

---

## File Map

| File | Change |
|------|--------|
| `crates/sokm-multimodal/src/graph.rs` | Fields `pub` → `pub(crate)`; add `modal1()`, `modal2()`, `cross_edges()` accessors; add `compact_with_map()`; add `#[cfg(test)] set_cross_edge_for_test()`; migrate internal test sites |
| `crates/sokm-multimodal/src/modality.rs` | `compact()` delegates to `graph.compact_with_map()` instead of reimplementing the sequence; `kernel_count()` and `tick()` use `modal1()` / `modal2()` accessors |
| `crates/sokm-multimodal/src/network.rs` | Any `g.modal1` / `g.modal2` / `g.cross` accesses → accessor form (verify via compiler) |

---

## Task 1: Create branch

- [ ] **Step 1: Verify clean tree**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core status
```

Expected: nothing to commit, on `develop`.

- [ ] **Step 2: Create branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout -b refactor/gestalt-encapsulation
```

---

## Task 2: Change field visibility and add accessors in `graph.rs`

- [ ] **Step 1: Change visibility of three fields**

In `crates/sokm-multimodal/src/graph.rs`, find:

```rust
    pub modal1: KernelGraph<S1, K1>,
    pub modal2: KernelGraph<S2, K2>,
    pub cross: CrossEdgeStore,
    pub dim1: usize,
    pub dim2: usize,
```

Replace with:

```rust
    pub(crate) modal1: KernelGraph<S1, K1>,
    pub(crate) modal2: KernelGraph<S2, K2>,
    pub(crate) cross: CrossEdgeStore,
    pub dim1: usize,  // remain pub — read-only config, no invariant to protect
    pub dim2: usize,  // remain pub — read-only config, no invariant to protect
```

- [ ] **Step 2: Add read-only accessors**

In the `impl<S1, S2, K1, K2> GestaltKernelGraph<S1, S2, K1, K2>` block, after the existing `kernel_count_modal1` / `kernel_count_modal2` methods, add:

```rust
    pub fn modal1(&self) -> &KernelGraph<S1, K1> {
        &self.modal1
    }

    pub fn modal2(&self) -> &KernelGraph<S2, K2> {
        &self.modal2
    }

    pub fn cross_edges(&self) -> &CrossEdgeStore {
        &self.cross
    }
```

- [ ] **Step 3: Add `compact_with_map`**

After the existing `compact()` method (line ~223), add:

```rust
    pub fn compact_with_map(&mut self) -> (Vec<Option<usize>>, Vec<Option<usize>>)
    where
        S1: Reindex,
        S2: Reindex,
    {
        let map1 = self.modal1.compact_with_map();
        let map2 = self.modal2.compact_with_map();
        self.cross.reindex(&map1, &map2);
        (map1, map2)
    }
```

Then make existing `compact()` delegate to it:

```rust
    pub fn compact(&mut self) -> (usize, usize)
    where
        S1: Reindex,
        S2: Reindex,
    {
        let (map1, map2) = self.compact_with_map();
        (
            map1.iter().filter(|m| m.is_none()).count(),
            map2.iter().filter(|m| m.is_none()).count(),
        )
    }
```

- [ ] **Step 4: Add `#[cfg(test)]` escape hatch for cross edge setup**

After the `compact_with_map` method, add:

```rust
    #[cfg(test)]
    pub(crate) fn set_cross_edge_for_test(&mut self, i: usize, j: usize, w: f64) {
        self.cross.set(i, j, w);
    }
```

- [ ] **Step 5: Build to enumerate broken external callers**

```bash
cargo build --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```

Expected: errors for every external site accessing `modal1`, `modal2`, `cross` directly. This is the migration list.

---

## Task 3: Migrate test sites in `graph.rs` that use `g.cross.set()`

Two tests use `g.cross.set()` directly:
- `gestalt_compact_drops_cross_edges_involving_extinct_kernel` (lines 514–515)
- `inactivity_pruning_fires` (line 640)

- [ ] **Step 1: Replace `g.cross.set(...)` calls**

In `gestalt_compact_drops_cross_edges_involving_extinct_kernel`:
```rust
g.cross.set(0, 0, 0.5);
g.cross.set(1, 0, 0.3);
```
→
```rust
g.set_cross_edge_for_test(0, 0, 0.5);
g.set_cross_edge_for_test(1, 0, 0.3);
```

In `inactivity_pruning_fires`:
```rust
g.cross.set(0, 0, 0.5);
CrossStore::touch(&mut g.cross, 0, 0, 0);
```
→
```rust
g.set_cross_edge_for_test(0, 0, 0.5);
CrossStore::touch(g.cross_edges_mut_for_test(), 0, 0, 0);
```

Note: `CrossStore::touch` requires `&mut CrossEdgeStore`. Add a second test accessor:

```rust
    #[cfg(test)]
    pub(crate) fn cross_edges_mut_for_test(&mut self) -> &mut CrossEdgeStore {
        &mut self.cross
    }
```

`CrossStore` is already imported in the test module (`use crate::cross::CrossStore;` at line 304 of `graph.rs`). Do not add a duplicate import.

- [ ] **Step 2: Replace remaining `g.cross.edge_count()` and `g.modal1.kernel_count()` in tests**

Grep for remaining bare field accesses in the test block:

```bash
grep -n "g\.cross\.\|g\.modal1\.\|g\.modal2\.\|g2\.cross\.\|g2\.modal" \
  /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-multimodal/src/graph.rs
```

For each hit:
- `g.cross.edge_count()` → `g.cross_edge_count()` (method already exists)
- `g.modal1.kernel_count()` → `g.kernel_count_modal1()` (method already exists)
- `g.modal2.kernel_count()` → `g.kernel_count_modal2()` (method already exists)

---

## Task 4: Migrate `ConfiguredGestaltModality::compact` in `modality.rs`

Current implementation (lines 85–96) reimplements the compact-with-reindex sequence:

```rust
fn compact(&mut self) -> Vec<Option<usize>> {
    let n1 = self.graph.modal1.kernel_count();
    let n2 = self.graph.modal2.kernel_count();
    let map1 = self.graph.modal1.compact_with_map();
    let map2 = self.graph.modal2.compact_with_map();
    self.graph.cross.reindex(&map1, &map2);
    let new_n1 = self.graph.modal1.kernel_count();
    let mut merged = Vec::with_capacity(n1 + n2);
    merged.extend_from_slice(&map1);
    merged.extend(map2.iter().map(|m| m.map(|i| i + new_n1)));
    merged
}
```

Replace with:

```rust
fn compact(&mut self) -> Vec<Option<usize>> {
    let n1 = self.graph.kernel_count_modal1();
    let n2 = self.graph.kernel_count_modal2();
    let (map1, map2) = self.graph.compact_with_map();
    let new_n1 = self.graph.kernel_count_modal1();
    let mut merged = Vec::with_capacity(n1 + n2);
    merged.extend_from_slice(&map1);
    merged.extend(map2.iter().map(|m| m.map(|i| i + new_n1)));
    merged
}
```

Also update all direct field accesses in `tick` and `kernel_count` (lines 54, 61, 70, 86–91, 99). Complete list — every occurrence must be migrated:

| Old | New |
|-----|-----|
| `self.graph.modal1.kernel_count()` | `self.graph.kernel_count_modal1()` |
| `self.graph.modal2.kernel_count()` | `self.graph.kernel_count_modal2()` |
| `self.graph.modal1.kernels().class_opt(i)` | `self.graph.modal1().kernels().class_opt(i)` |
| `self.graph.modal2.kernels().class_opt(i)` | `self.graph.modal2().kernels().class_opt(i)` |
| `self.graph.modal1.compact_with_map()` | removed — replaced by `self.graph.compact_with_map()` call |
| `self.graph.modal2.compact_with_map()` | removed — replaced by `self.graph.compact_with_map()` call |
| `self.graph.cross.reindex(...)` | removed — handled inside `compact_with_map()` |

Note: the `extend` closure in `tick` (line 70) also calls `self.graph.modal2.kernels().class_opt(i)` — migrate it alongside line 61. Same accessor pattern.

---

## Task 5: Migrate any remaining callers (compiler-guided)

At this point the build from Task 2 Step 5 should have enumerated all remaining sites. Fix each one following the accessor pattern.

Check `network.rs` specifically:

```bash
grep -n "\.modal1\b\|\.modal2\b\|\.cross\b" \
  /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-multimodal/src/network.rs
```

Expected: no hits (network operates through `ConfiguredGestaltModality`, not `GestaltKernelGraph` directly). If hits appear, migrate with the accessor methods.

---

## Task 6: Update decision README

- [ ] **Step 1: Add entry**

In `docs/decisions/README.md`, under the `v0.4.0` Architecture table, add:

```markdown
| [gestalt-field-encapsulation](0.4.0/gestalt-field-encapsulation.md) | `modal1`/`modal2`/`cross` made `pub(crate)`; read-only accessors added; `compact_with_map` eliminates duplicated compact sequence |
```

---

## Task 7: Build, test, commit

- [ ] **Step 1: Full build**

```bash
cargo build --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```

Expected: no errors.

- [ ] **Step 2: Clippy**

```bash
cargo clippy --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -- -D warnings 2>&1 | grep "^error\["
```

Expected: no errors.

- [ ] **Step 3: Tests**

```bash
cargo test --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | tail -5
```

Expected: all pass, same count as before.

- [ ] **Step 4: Commit**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm-multimodal/src/graph.rs \
  crates/sokm-multimodal/src/modality.rs \
  docs/decisions/0.4.0/gestalt-field-encapsulation.md \
  docs/decisions/README.md
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit \
  -m "refactor(multimodal): encapsulate GestaltKernelGraph fields; add compact_with_map"
```
