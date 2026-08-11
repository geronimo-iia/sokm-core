# Rename AosKernelStore → DefaultKernelStore Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename `AosKernelStore` → `DefaultKernelStore` and `AosKernelGraph` → `DefaultKernelGraph` across all source files, docs, and plans. Breaking API change, intentional — no compat shim.

**Architecture:** Pure rename, no behaviour change. All occurrences are in `sokm-kernel`. Two logical changes: (1) struct/type alias rename in source + tests + benches + examples, (2) docs update. One commit each.

**Tech Stack:** Rust 1.95, sokm workspace

---

## Task 1: Rename in source (src/, benches/, examples/)

**Files:**
- Modify: `crates/sokm-kernel/src/store.rs` — struct definition + impl blocks + all test uses
- Modify: `crates/sokm-kernel/src/graph.rs` — default type param + type alias + import
- Modify: `crates/sokm-kernel/src/lib.rs` — pub use exports
- Modify: `crates/sokm-kernel/src/growth.rs` — test uses
- Modify: `crates/sokm-kernel/src/query.rs` — test uses
- Modify: `crates/sokm-kernel/src/stm.rs` — test uses
- Modify: `crates/sokm-kernel/benches/kernel.rs` — bench uses
- Modify: `crates/sokm-kernel/examples/profile_gaussian.rs` — example use

- [ ] **Step 1: Rename in store.rs**

Replace all occurrences of `AosKernelStore` with `DefaultKernelStore` in `crates/sokm-kernel/src/store.rs`.

```
pub struct DefaultKernelStore { ... }
impl DefaultKernelStore { ... }
impl Default for DefaultKernelStore { ... }
impl KernelStore for DefaultKernelStore { ... }
// all test uses: let mut store = DefaultKernelStore::new();
// serde test: let back: DefaultKernelStore = rmp_serde::from_slice(&bytes).unwrap();
```

- [ ] **Step 2: Rename in graph.rs**

```rust
use crate::store::{DefaultKernelStore, KernelStore};

pub struct KernelGraph<S: EdgeStore<usize>, K: KernelStore = DefaultKernelStore> { ... }

pub type DefaultKernelGraph<S> = KernelGraph<S, DefaultKernelStore>;
```

- [ ] **Step 3: Rename in lib.rs**

```rust
pub use store::{DefaultKernelStore, KernelStore};
pub use graph::{DefaultKernelGraph, KernelGraph, KernelTickReport};
```

- [ ] **Step 4: Rename in growth.rs, query.rs, stm.rs**

Replace all `AosKernelStore` with `DefaultKernelStore` in:
- `use crate::store::AosKernelStore;` → `use crate::store::DefaultKernelStore;`
- `let mut store = AosKernelStore::new();` → `let mut store = DefaultKernelStore::new();`
- `fn make_store(n: usize) -> AosKernelStore` → `fn make_store(n: usize) -> DefaultKernelStore`

- [ ] **Step 4b: Rename test function names in store.rs**

9 test functions are prefixed `aos_` — rename to `default_`:

| Old name | New name |
|----------|----------|
| `aos_store_push_and_len` | `default_store_push_and_len` |
| `aos_store_centroid_roundtrip` | `default_store_centroid_roundtrip` |
| `aos_push_none_class_creates_unlabelled` | `default_push_none_class_creates_unlabelled` |
| `aos_class_opt_returns_none_for_unlabelled` | `default_class_opt_returns_none_for_unlabelled` |
| `aos_set_class_assigns_label` | `default_set_class_assigns_label` |
| `aos_set_class_noop_if_already_labelled` | `default_set_class_noop_if_already_labelled` |
| `aos_store_min_excitation_idx` | `default_store_min_excitation_idx` |
| `aos_store_msgpack_roundtrip` | `default_store_msgpack_roundtrip` |
| `aos_is_extinct_false_on_new_kernel` | `default_is_extinct_false_on_new_kernel` |
| `aos_kernel_marked_extinct_after_mark_extinct` | `default_kernel_marked_extinct_after_mark_extinct` |
| `aos_compact_extinct_reduces_len` | `default_compact_extinct_reduces_len` |
| `aos_compact_extinct_returns_correct_mapping` | `default_compact_extinct_returns_correct_mapping` |

- [ ] **Step 5: Rename in benches/kernel.rs**

```rust
use sokm_kernel::store::DefaultKernelStore;

fn make_kernels(n: usize, d: usize) -> DefaultKernelStore {
    let mut store = DefaultKernelStore::new();
    ...
}
```

- [ ] **Step 6: Rename in examples/profile_gaussian.rs**

```rust
use sokm_kernel::store::{DefaultKernelStore, KernelStore};

let mut store = DefaultKernelStore::new();
```

- [ ] **Step 7: Build and test**

```bash
cargo build --workspace
cargo test --workspace
```

Expected: all pass, no `AosKernelStore` or `AosKernelGraph` references remaining in `src/`, `benches/`, `examples/`.

- [ ] **Step 8: Verify no stale references**

```bash
grep -rn "AosKernelStore\|AosKernelGraph\|fn aos_" crates/ --include="*.rs"
```

Expected: zero matches.

- [ ] **Step 9: Commit**

```bash
git add crates/sokm-kernel/src/store.rs \
        crates/sokm-kernel/src/graph.rs \
        crates/sokm-kernel/src/lib.rs \
        crates/sokm-kernel/src/growth.rs \
        crates/sokm-kernel/src/query.rs \
        crates/sokm-kernel/src/stm.rs \
        crates/sokm-kernel/benches/kernel.rs \
        crates/sokm-kernel/examples/profile_gaussian.rs
git commit -m "refactor(kernel): rename AosKernelStore/Graph to DefaultKernelStore/Graph"
```

---

## Task 2: Update docs and decision records

**Files:**
- Modify: `crates/sokm-kernel/README.md` — usage example, API table, design notes
- Modify: `docs/decisions/README.md` — decision table entry
- Modify: `docs/decisions/0.1.0/aos-kernel-store.md` — decision title and body
- Modify: `AGENTS.md` — design invariants section references `AosKernelStore`

- [ ] **Step 1: Update README.md**

Replace:
- `The \`Aos\` prefix (e.g. \`AosKernelGraph\`, \`AosKernelStore\`) denotes Array-of-Structs kernel storage — the only provided implementation.` → remove this paragraph entirely (prefix no longer exists)
- `use sokm_kernel::{AosKernelGraph, KernelConfig, KernelGraph};` → `use sokm_kernel::{DefaultKernelGraph, KernelConfig, KernelGraph};`
- `let mut graph: AosKernelGraph = KernelGraph::new(` → `let mut graph: DefaultKernelGraph = KernelGraph::new(`
- API table row: `AosKernelStore::push(centroid, sigma, label)` → `DefaultKernelStore::push(centroid, sigma, label)`
- Design notes section: `**\`AosKernelStore\` only:**` → `**\`DefaultKernelStore\` only:**` and update body text accordingly

- [ ] **Step 2: Update docs/decisions/README.md**

```markdown
| [default-kernel-store](0.1.0/default-kernel-store.md) | DefaultKernelStore only — SoA variant was 1.07× faster, within noise; bottleneck is FPU not layout |
```

- [ ] **Step 3: Rename and update docs/decisions/0.1.0/aos-kernel-store.md**

Rename file to `default-kernel-store.md`. Update title and all occurrences of `AosKernelStore` → `DefaultKernelStore`, `SoaKernelStore` stays (it is the rejected alternative, name unchanged).

```bash
git mv docs/decisions/0.1.0/aos-kernel-store.md docs/decisions/0.1.0/default-kernel-store.md
```

- [ ] **Step 4: Update AGENTS.md**

In the Design invariants section, replace:
```
- **`SparseEdgeStore` CSR+pending exclusivity**: ...
```
No change needed there. But find and replace:
`**`AosKernelStore` only**` reference if present → `**`DefaultKernelStore` only**`.

- [ ] **Step 5: Verify no stale references remain anywhere**

```bash
grep -rn "AosKernelStore\|AosKernelGraph" . --include="*.rs" --include="*.md" | grep -v "target/" | grep -v ".claude/plans/"
```

Expected: zero matches (plan files are historical, skip them).

- [ ] **Step 6: Run final checks**

```bash
cargo test --workspace
cargo doc --workspace --no-deps
cargo clippy --all-targets -- -D warnings
```

Expected: all clean.

- [ ] **Step 7: Commit**

```bash
git add crates/sokm-kernel/README.md \
        docs/decisions/README.md \
        docs/decisions/0.1.0/default-kernel-store.md \
        AGENTS.md
git commit -m "docs: update all references AosKernelStore/Graph → DefaultKernelStore/Graph"
```