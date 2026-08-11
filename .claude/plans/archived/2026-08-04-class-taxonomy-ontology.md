# Class Taxonomy & Modality Ontology Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `ClassRegistry`, `ModalityDescriptor`, and `NetworkOntology` to `sokm`; surface `(kernel_idx, class)` pairs from label inheritance through all report types up to `NetworkTickReport`.

**Architecture:** Four independent-then-cascading tasks. Task 1 adds pure advisory types to `sokm` with no cascade. Task 2 changes `KernelTickReport::newly_labelled` from `usize` to `Vec<(usize, u32)>` in `sokm-kernel` — breaking, touches 2 callers. Task 3 adds `ModalityReport::newly_labelled` + `#[non_exhaustive]` — cascades to the three current adapter `tick` impls (`ConfiguredModality`, both emotion impls, `ConfiguredGestaltModality`); `ModalNetwork` does not currently implement `Modality` (pending). Task 4 adds `NetworkTickReport::newly_labelled` and `ModalNetworkBuilder::with_descriptor`/`build_with_ontology`.

**Tech Stack:** Rust stable, no new dependencies. `serde` feature-gated on existing pattern. Baseline: 406 tests.

---

## File map

| File | Action |
|---|---|
| `crates/sokm/src/registry.rs` | Create — `ClassEntry`, `ClassRegistry`, `ModalityDescriptor`, `NetworkOntology` |
| `crates/sokm/src/lib.rs` | Modify — pub use registry types |
| `crates/sokm/src/modality.rs` | Modify — add `#[non_exhaustive]` + `newly_labelled` to `ModalityReport` |
| `crates/sokm-kernel/src/graph.rs` | Modify — `newly_labelled: usize` → `Vec<(usize, u32)>`, push pairs, fix 2 tests |
| `crates/sokm-kernel/src/modality.rs` | Modify — map `report.newly_labelled` into `ModalityReport` |
| `crates/sokm-emotion/src/modality.rs` | Modify — both `impl Modality` tick impls |
| `crates/sokm-multimodal/src/modality.rs` | Modify — `ConfiguredGestaltModality::tick` |
| `crates/sokm-multimodal/src/network.rs` | Modify — `NetworkTickReport`, `ModalNetwork::tick`, `ModalNetworkBuilder` |
| `crates/sokm-multimodal/src/lib.rs` | Modify — pub use `NetworkOntology` re-export from sokm |

---

### Task 1: `ClassRegistry`, `ModalityDescriptor`, `NetworkOntology` in `sokm`

**Files:**
- Create: `crates/sokm/src/registry.rs`
- Modify: `crates/sokm/src/lib.rs`

- [ ] **Step 1: Create `crates/sokm/src/registry.rs`**

```rust
use std::collections::HashMap;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub struct ClassEntry {
    pub name: String,
    pub description: Option<String>,
    pub created_tick: u64,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct ClassRegistry {
    entries: HashMap<u32, ClassEntry>,
}

impl ClassRegistry {
    pub fn register(&mut self, class: u32, entry: ClassEntry) -> Option<ClassEntry> {
        self.entries.insert(class, entry)
    }

    pub fn get(&self, class: u32) -> Option<&ClassEntry> {
        self.entries.get(&class)
    }

    pub fn contains(&self, class: u32) -> bool {
        self.entries.contains_key(&class)
    }

    pub fn get_or_name(&self, class: u32) -> String {
        self.entries
            .get(&class)
            .map(|e| e.name.clone())
            .unwrap_or_else(|| format!("class_{class}"))
    }

    /// Reverse lookup: name → class id.
    pub fn class_for_name(&self, name: &str) -> Option<u32> {
        self.entries.iter().find(|(_, e)| e.name == name).map(|(&c, _)| c)
    }

    /// Next unoccupied class id (max + 1, or 0 if empty).
    ///
    /// Note: wraps on `u32::MAX` — caller must guard if registry is near saturation.
    pub fn next_available(&self) -> u32 {
        self.entries.keys().max().map(|m| m.wrapping_add(1)).unwrap_or(0)
    }

    pub fn remove(&mut self, class: u32) -> Option<ClassEntry> {
        self.entries.remove(&class)
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, &ClassEntry)> {
        self.entries.iter().map(|(&c, e)| (c, e))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct ModalityDescriptor {
    pub name: String,
    pub description: Option<String>,
    pub domain: Option<String>,
    pub input_dim: Option<usize>,
}

/// Human-readable ontology for a `ModalNetwork`.
///
/// Index-aligned with the network's modality registration order.
/// Purely advisory — no algorithm path reads this.
/// Serialized independently from the network (no serde on `ModalNetwork`).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct NetworkOntology {
    pub modalities: Vec<ModalityDescriptor>,
    pub classes: ClassRegistry,
}

impl NetworkOntology {
    /// Push a descriptor and return its index (mirrors `ModalNetwork::add_modality`).
    pub fn add_modality(&mut self, desc: ModalityDescriptor) -> usize {
        let idx = self.modalities.len();
        self.modalities.push(desc);
        idx
    }

    pub fn set_modality(&mut self, idx: usize, desc: ModalityDescriptor) {
        if idx >= self.modalities.len() {
            self.modalities.resize_with(idx + 1, ModalityDescriptor::default);
        }
        self.modalities[idx] = desc;
    }

    pub fn modality(&self, idx: usize) -> Option<&ModalityDescriptor> {
        self.modalities.get(idx)
    }

    pub fn modality_count(&self) -> usize {
        self.modalities.len()
    }

    /// Iterate `(idx, descriptor)` pairs — useful for serializing to a store table.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &ModalityDescriptor)> {
        self.modalities.iter().enumerate()
    }

    /// Reverse lookup: modality name → `(idx, descriptor)`.
    pub fn modality_by_name(&self, name: &str) -> Option<(usize, &ModalityDescriptor)> {
        self.modalities.iter().enumerate().find(|(_, d)| d.name == name)
    }

    pub fn describe_class(&self, class: u32) -> String {
        self.classes.get_or_name(class)
    }

    /// Human-readable label for an activation: `"audio/bark"`, `"audio/unlabelled"`,
    /// `"unknown_2/bark"`.
    ///
    /// Never panics — out-of-range `modal_idx` produces `"unknown_{modal_idx}/..."`.
    pub fn describe_activation(&self, modal_idx: usize, kernel_class: Option<u32>) -> String {
        let modal_name = self
            .modalities
            .get(modal_idx)
            .map(|d| d.name.as_str())
            .unwrap_or("")
            .to_owned();
        let modal_name = if modal_name.is_empty() {
            format!("unknown_{modal_idx}")
        } else {
            modal_name
        };
        let class_name = match kernel_class {
            Some(c) => self.classes.get_or_name(c),
            None => "unlabelled".to_owned(),
        };
        format!("{modal_name}/{class_name}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_register_get_roundtrip() {
        let mut r = ClassRegistry::default();
        r.register(1, ClassEntry { name: "facts".into(), description: None, created_tick: 0 });
        assert_eq!(r.get(1).unwrap().name, "facts");
        assert!(r.contains(1));
        assert!(!r.contains(2));
    }

    #[test]
    fn registry_get_or_name_fallback() {
        let r = ClassRegistry::default();
        assert_eq!(r.get_or_name(99), "class_99");
    }

    #[test]
    fn registry_class_for_name() {
        let mut r = ClassRegistry::default();
        r.register(3, ClassEntry { name: "tasks".into(), description: None, created_tick: 0 });
        assert_eq!(r.class_for_name("tasks"), Some(3));
        assert_eq!(r.class_for_name("missing"), None);
    }

    #[test]
    fn registry_next_available_empty() {
        assert_eq!(ClassRegistry::default().next_available(), 0);
    }

    #[test]
    fn registry_next_available_nonempty() {
        let mut r = ClassRegistry::default();
        r.register(5, ClassEntry { name: "x".into(), description: None, created_tick: 0 });
        assert_eq!(r.next_available(), 6);
    }

    #[test]
    fn ontology_add_and_iter() {
        let mut o = NetworkOntology::default();
        let idx = o.add_modality(ModalityDescriptor { name: "audio".into(), ..Default::default() });
        assert_eq!(idx, 0);
        assert_eq!(o.modality_count(), 1);
        let pairs: Vec<_> = o.iter().collect();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].1.name, "audio");
    }

    #[test]
    fn ontology_modality_by_name() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor { name: "audio".into(), ..Default::default() });
        o.add_modality(ModalityDescriptor { name: "semantic".into(), ..Default::default() });
        let (idx, _) = o.modality_by_name("semantic").unwrap();
        assert_eq!(idx, 1);
        assert!(o.modality_by_name("vision").is_none());
    }

    #[test]
    fn ontology_describe_activation_named() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor { name: "audio".into(), ..Default::default() });
        o.classes.register(3, ClassEntry { name: "bark".into(), description: None, created_tick: 0 });
        assert_eq!(o.describe_activation(0, Some(3)), "audio/bark");
    }

    #[test]
    fn ontology_describe_activation_unlabelled() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor { name: "audio".into(), ..Default::default() });
        assert_eq!(o.describe_activation(0, None), "audio/unlabelled");
    }

    #[test]
    fn ontology_describe_activation_unknown_modal() {
        let o = NetworkOntology::default();
        assert_eq!(o.describe_activation(5, Some(1)), "unknown_5/class_1");
    }

    #[test]
    fn ontology_set_modality_extends_vec() {
        let mut o = NetworkOntology::default();
        o.set_modality(2, ModalityDescriptor { name: "vision".into(), ..Default::default() });
        assert_eq!(o.modality_count(), 3);
        assert_eq!(o.modality(2).unwrap().name, "vision");
        assert_eq!(o.modality(0).unwrap().name, ""); // default-filled gaps
    }
}
```

- [ ] **Step 2: Export from `crates/sokm/src/lib.rs`**

Add after the existing `pub mod modality;` line:

```rust
pub(crate) mod registry;
pub use registry::{ClassEntry, ClassRegistry, ModalityDescriptor, NetworkOntology};
```

- [ ] **Step 3: Run tests**

```bash
cd /path/to/sokm-core && cargo test -p sokm --quiet
```

Expected: all existing tests pass + 11 new registry/ontology tests (5 registry + 6 ontology).

- [ ] **Step 4: Commit**

```bash
git add crates/sokm/src/registry.rs crates/sokm/src/lib.rs
git commit -m "feat(sokm): add ClassRegistry, ModalityDescriptor, NetworkOntology"
```

---

### Task 2: `KernelTickReport::newly_labelled` → `Vec<(usize, u32)>`

**Files:**
- Modify: `crates/sokm-kernel/src/graph.rs`

Breaking change: `usize` → `Vec<(usize, u32)>`. Two tests use `.newly_labelled > 0` or
`+` on the count — both must be fixed.

- [ ] **Step 1: Change the struct field and initialization**

In `graph.rs` at line 22, change:
```rust
    /// Unlabelled kernels that inherited a class label this tick. [Hoya §4.3]
    pub newly_labelled: usize,
```
to:
```rust
    /// Unlabelled kernels that inherited a class label this tick: `(kernel_idx, class)`. [Hoya §4.3]
    pub newly_labelled: Vec<(usize, u32)>,
```

- [ ] **Step 2: Change the label inheritance loop in `tick` (~line 377)**

Change:
```rust
        let mut newly_labelled = 0usize;
        if kernel_cfg.label_inherit_threshold != u32::MAX {
```
to:
```rust
        let mut newly_labelled: Vec<(usize, u32)> = Vec::new();
        if kernel_cfg.label_inherit_threshold != u32::MAX {
```

Change the push site (~line 402–405):
```rust
                        if *count >= kernel_cfg.label_inherit_threshold {
                            self.kernels.set_class(i, label);
                            self.coactivation_counts.remove(&(i, j));
                            newly_labelled += 1;
                            break;
                        }
```
to:
```rust
                        if *count >= kernel_cfg.label_inherit_threshold {
                            self.kernels.set_class(i, label);
                            self.coactivation_counts.remove(&(i, j));
                            newly_labelled.push((i, label));
                            break;
                        }
```

- [ ] **Step 3: Fix the two broken tests**

Test `newly_labelled_reported_in_tick_report` (~line 1389) uses:
```rust
        let total_labelled = r1.newly_labelled + r2.newly_labelled;
        assert!(total_labelled > 0, ...);
```
Change to:
```rust
        let total_labelled = r1.newly_labelled.len() + r2.newly_labelled.len();
        assert!(total_labelled > 0, ...);
```

Test `unlabelled_kernel_inherits_class_after_threshold_coactivations` (~line 1441)
uses `if r.newly_labelled > 0`. Change to `if !r.newly_labelled.is_empty()`.

Also update the test to verify the pair content — change the assertion block to:
```rust
            if !r.newly_labelled.is_empty() {
                for &(kernel_idx, inherited_class) in &r.newly_labelled {
                    assert_eq!(inherited_class, 1u32);
                    let _ = kernel_idx; // index is implementation-defined
                }
                found = true;
                break;
            }
```

- [ ] **Step 4: Run tests**

```bash
cargo test -p sokm-kernel --quiet
```

Expected: same count as before (no new tests added here — existing tests cover the behavior).

- [ ] **Step 5: Commit**

```bash
git add crates/sokm-kernel/src/graph.rs
git commit -m "feat(sokm-kernel): newly_labelled carries (kernel_idx, class) pairs"
```

---

### Task 3: `ModalityReport` — `#[non_exhaustive]` + `newly_labelled` field

**Files:**
- Modify: `crates/sokm/src/modality.rs`
- Modify: `crates/sokm-kernel/src/modality.rs`
- Modify: `crates/sokm-emotion/src/modality.rs`
- Modify: `crates/sokm-multimodal/src/modality.rs`

Three current adapter `tick` impls must populate `newly_labelled` (`ConfiguredModality`,
both emotion impls, `ConfiguredGestaltModality`). `ModalNetwork` does not yet implement
`Modality` — not touched here. The `ModalityReport` literal in each file gets a new field.

- [ ] **Step 1: Update `ModalityReport` in `crates/sokm/src/modality.rs`**

Change:
```rust
#[derive(Debug, Clone)]
pub struct ModalityReport {
```
to:
```rust
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModalityReport {
```

Add the new field after `newly_extinct`:
```rust
    pub newly_extinct: usize,
    /// Kernels that inherited a class label this tick via label inheritance. `(kernel_idx, class)`.
    pub newly_labelled: Vec<(usize, u32)>,
    pub event_time: u64,
```

- [ ] **Step 2: Update `ConfiguredModality::tick` in `crates/sokm-kernel/src/modality.rs`**

The `ModalityReport` literal at line 63 currently has 4 fields. Add `newly_labelled`:

```rust
        ModalityReport {
            activated,
            grew: report.grew,
            newly_extinct: report.newly_extinct,
            newly_labelled: report.newly_labelled,   // report is owned — move, not clone
            event_time: input.event_time,
        }
```

- [ ] **Step 3: Update `impl Modality for EmotionalKernelGraph` in `crates/sokm-emotion/src/modality.rs` (line 32)**

```rust
        ModalityReport {
            activated,
            grew: report.kernel.grew,
            newly_extinct: report.kernel.newly_extinct,
            newly_labelled: report.kernel.newly_labelled,   // report is owned — move
            event_time: input.event_time,
        }
```

- [ ] **Step 4: Update `impl Modality for EmotionalConfiguredModality` in `crates/sokm-emotion/src/modality.rs` (line 104)**

```rust
        ModalityReport {
            activated,
            grew: report.kernel.grew,
            newly_extinct: report.kernel.newly_extinct,
            newly_labelled: report.kernel.newly_labelled,   // report is owned — move
            event_time: input.event_time,
        }
```

- [ ] **Step 5: Update `ConfiguredGestaltModality::tick` in `crates/sokm-multimodal/src/modality.rs` (line 72)**

`ConfiguredGestaltModality` wraps two `KernelGraph`s. Both `report.modal1.newly_labelled`
and `report.modal2.newly_labelled` carry kernel indices local to their sub-graph. The
`activated` vec already offsets modal2 indices by `offset` — do the same for
`newly_labelled`:

```rust
        let mut newly_labelled = report.modal1.newly_labelled;   // owned — move
        newly_labelled.extend(
            report.modal2.newly_labelled.iter().map(|&(idx, class)| (idx + offset, class))
        );
        ModalityReport {
            activated,
            grew: report.modal1.grew || report.modal2.grew,
            newly_extinct: report.modal1.newly_extinct + report.modal2.newly_extinct,
            newly_labelled,
            event_time: input.event_time,
        }
```

Note: `offset` is `self.graph.modal1.kernel_count()` — already computed at line 54 of the current file.

- [ ] **Step 6: Run tests**

```bash
cargo test --quiet
```

Expected: 406 tests pass (all suites — no new tests needed here, existing adapter tests cover tick).

- [ ] **Step 7: Commit**

```bash
git add crates/sokm/src/modality.rs \
        crates/sokm-kernel/src/modality.rs \
        crates/sokm-emotion/src/modality.rs \
        crates/sokm-multimodal/src/modality.rs
git commit -m "feat(sokm): ModalityReport gains newly_labelled and non_exhaustive"
```

---

### Task 4: `NetworkTickReport::newly_labelled` + `ModalNetworkBuilder` ontology support

**Files:**
- Modify: `crates/sokm-multimodal/src/network.rs`
- Modify: `crates/sokm-multimodal/src/lib.rs`

- [ ] **Step 1: Add `newly_labelled` to `NetworkTickReport`**

`NetworkTickReport` is already `#[non_exhaustive]` — no semver issue. Add field:

```rust
pub struct NetworkTickReport {
    pub modalities: Vec<ModalityReport>,
    pub cross_strengthened: usize,
    pub cross_pruned: usize,
    /// All label inheritance events this tick: `(modal_idx, kernel_idx, class)`.
    pub newly_labelled: Vec<(usize, usize, u32)>,
}
```

- [ ] **Step 2: Populate `newly_labelled` in `ModalNetwork::tick`**

After collecting `reports` (after line 109), before the cross-edge phase, build the vec:

```rust
        let newly_labelled: Vec<(usize, usize, u32)> = reports
            .iter()
            .enumerate()
            .flat_map(|(modal_idx, r)| {
                r.newly_labelled.iter().map(move |&(kernel_idx, class)| (modal_idx, kernel_idx, class))
            })
            .collect();
```

Update the `NetworkTickReport` literal at the end of `tick`:

```rust
        NetworkTickReport {
            modalities: reports,
            cross_strengthened: total_strengthened,
            cross_pruned: total_pruned,
            newly_labelled,
        }
```

- [ ] **Step 3: Add `ModalNetworkBuilder::with_descriptor` and `build_with_ontology`**

`ModalNetworkBuilder` is a consuming builder — add descriptor accumulation alongside modality accumulation. After the existing `add_modality` and `restore_cross` methods:

Extend the existing `use sokm::{...}` import at the top of `network.rs` to include the
new types — do NOT add a second `use sokm::` line:

```rust
use sokm::{ModalInput, Modality, ModalityReport, ModalityDescriptor, NetworkOntology};
```

Then update the builder struct and impl:

```rust
pub struct ModalNetworkBuilder {
    network: ModalNetwork,
    ontology: NetworkOntology,   // new field
}

impl ModalNetworkBuilder {
    pub fn new(cross_cfg: CrossSokmConfig) -> Self {
        Self {
            network: ModalNetwork::new(cross_cfg),
            ontology: NetworkOntology::default(),
        }
    }

    pub fn add_modality(mut self, modality: Box<dyn Modality>) -> Self {
        self.network.add_modality(modality);
        self
    }

    /// Attach a descriptor for the most recently added modality.
    /// Must be called after `add_modality`.
    pub fn with_descriptor(mut self, desc: sokm::ModalityDescriptor) -> Self {
        assert!(
            self.network.modality_count() > 0,
            "with_descriptor must be called after add_modality"
        );
        let idx = self.network.modality_count() - 1;
        self.ontology.set_modality(idx, desc);
        self
    }

    pub fn restore_cross(mut self, src: usize, dst: usize, store: CrossEdgeStore) -> Self {
        assert!(src < self.network.modalities.len(), "src modality index out of bounds");
        assert!(dst < self.network.modalities.len(), "dst modality index out of bounds");
        self.network.cross.insert((src, dst), store);
        self
    }

    pub fn build(self) -> ModalNetwork {
        self.network
    }

    /// Build and return both the network and its ontology.
    pub fn build_with_ontology(self) -> (ModalNetwork, NetworkOntology) {
        (self.network, self.ontology)
    }
}
```

- [ ] **Step 4: Add two tests in `network.rs`**

In the existing `#[cfg(test)]` block:

```rust
    #[test]
    fn network_tick_report_newly_labelled_empty_by_default() {
        // label_inherit_threshold defaults to u32::MAX (disabled) — no inheritance fires
        let mut net = ModalNetwork::new(CrossSokmConfig::default());
        net.add_modality(Box::new(make_modality()));
        net.add_modality(Box::new(make_modality()));
        net.connect(0, 1);
        let report = net.tick(
            &[&[1.0, 0.0], &[0.0, 1.0]],
            &[
                ModalInput { class: Some(1), event_time: 0 },
                ModalInput { class: Some(1), event_time: 0 },
            ],
        );
        assert!(report.newly_labelled.is_empty());
    }

    #[test]
    fn builder_with_descriptor_and_build_with_ontology() {
        use sokm::{ModalityDescriptor, NetworkOntology};
        let (net, ontology) = ModalNetworkBuilder::new(CrossSokmConfig::default())
            .add_modality(Box::new(make_modality()))
            .with_descriptor(ModalityDescriptor { name: "audio".into(), ..Default::default() })
            .add_modality(Box::new(make_modality()))
            .with_descriptor(ModalityDescriptor { name: "semantic".into(), ..Default::default() })
            .build_with_ontology();
        assert_eq!(net.modality_count(), 2);
        assert_eq!(ontology.modality(0).unwrap().name, "audio");
        assert_eq!(ontology.modality(1).unwrap().name, "semantic");
        assert_eq!(ontology.describe_activation(0, None), "audio/unlabelled");
    }
```

- [ ] **Step 5: Re-export `NetworkOntology` from `crates/sokm-multimodal/src/lib.rs`**

Add to the existing pub use block:

```rust
pub use sokm::{ClassEntry, ClassRegistry, ModalityDescriptor, NetworkOntology};
```

This lets downstream crates (`sokm-store`, `sokm-mcp`) use the multimodal crate as the
entry point without an extra `sokm` dep just for ontology types.

- [ ] **Step 6: Run full test suite**

```bash
cargo test --quiet
```

Expected: 406 + 11 registry/ontology tests (Task 1) + 2 network tests (Task 4) = ~419 passed.

- [ ] **Step 7: Run clippy**

```bash
cargo clippy --all-targets -- -D warnings
```

Expected: clean.

- [ ] **Step 8: Commit**

```bash
git add crates/sokm-multimodal/src/network.rs crates/sokm-multimodal/src/lib.rs
git commit -m "feat(sokm-multimodal): NetworkTickReport::newly_labelled, builder ontology support"
```

---

## Self-review

**Spec coverage:**
- `ClassRegistry` with all 8 methods ✓
- `ModalityDescriptor` ✓
- `NetworkOntology` with all accessor methods ✓
- `describe_activation` all four cases documented in code ✓
- `KernelTickReport::newly_labelled` → `Vec<(usize, u32)>` ✓
- `ModalityReport::newly_labelled` + `#[non_exhaustive]` ✓
- Three current adapter `tick` impls updated ✓ (`ModalNetwork-as-Modality` pending)
- `NetworkTickReport::newly_labelled` ✓
- `ModalNetworkBuilder::with_descriptor` + `build_with_ontology` ✓
- `NetworkOntology` re-exported from `sokm-multimodal` ✓

**Sequencing:** Each task compiles independently after the previous commit.
Task 1 adds types, no consumers yet. Task 2 is breaking in `sokm-kernel` only — the
`Modality` adapter in `sokm-kernel/src/modality.rs` doesn't read `newly_labelled` yet
(that's Task 3), so Task 2 compiles standalone. Task 3 adds the field to `ModalityReport`
and all adapters — requires Task 2. Task 4 requires Task 3.

**ConfiguredGestaltModality offset:** The `newly_labelled` offset uses `offset` which
is `self.graph.modal1.kernel_count()` computed before `activated` is built — correct,
same pattern as `activated` extension.

**No placeholders:** All code is complete.
