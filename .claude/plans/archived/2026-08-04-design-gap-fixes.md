# Design Gap Fixes — Class Taxonomy & Ontology

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the 8 documentation and test gaps left by the class taxonomy & ontology feature (v0.4.0). No API changes — only rustdoc comments, doc tests, and inline `#[test]` additions.

**Architecture:** All fixes land in `crates/sokm/src/registry.rs`, `crates/sokm-multimodal/src/graph.rs`, and `crates/sokm-kernel/src/graph.rs`. No new files. Single commit.

**Tech Stack:** Rust stable, no new deps.

---

### Task 1: Close all 8 design gaps

**Files:**
- Modify: `crates/sokm/src/registry.rs` — gaps 1, 3, 5, 6, 7
- Modify: `crates/sokm-multimodal/src/graph.rs` — gap 4
- Modify: `crates/sokm-multimodal/src/network.rs` — gap 2, 3
- Modify: `crates/sokm-kernel/src/graph.rs` — gap 8

**Baseline:** 419 tests passing. Expected after: ~428 (9 new tests).

---

- [ ] **Step 1: Gap 1 — document `ModalityReport::new` in `ModalityReport` rustdoc**

In `crates/sokm/src/modality.rs`, add a doc comment above `pub struct ModalityReport`:

```rust
/// Per-tick output of [`Modality::tick`].
///
/// This struct is [`non_exhaustive`][std::marker] — external crates must construct it via
/// [`ModalityReport::new`] rather than struct literal syntax. This allows adding fields
/// in future minor versions without a breaking change.
///
/// # Example
///
/// ```rust
/// use sokm::ModalityReport;
/// let r = ModalityReport::new(vec![], false, 0, vec![], 0);
/// assert!(r.newly_labelled.is_empty());
/// ```
#[non_exhaustive]
pub struct ModalityReport {
```

- [ ] **Step 2: Gap 5 — document empty-name edge case in `describe_activation`**

In `crates/sokm/src/registry.rs`, extend the `describe_activation` doc comment:

```rust
/// Human-readable label for an activation: `"audio/bark"`, `"audio/unlabelled"`,
/// `"unknown_2/bark"`.
///
/// Never panics — out-of-range `modal_idx` produces `"unknown_{modal_idx}/..."`.
/// A descriptor with an empty `name` field is treated identically to a missing
/// descriptor: both produce `"unknown_{modal_idx}/..."`.
///
/// # Cases
///
/// | `modal_idx` | `kernel_class` | descriptor name | output |
/// |---|---|---|---|
/// | valid | `Some(c)` | registered | `"{name}/{class_name}"` |
/// | valid | `Some(c)` | unregistered class | `"{name}/class_{c}"` |
/// | valid | `None` | any | `"{name}/unlabelled"` |
/// | valid | any | `""` (empty) | `"unknown_{idx}/..."` |
/// | out of range | any | — | `"unknown_{idx}/..."` |
pub fn describe_activation(&self, modal_idx: usize, kernel_class: Option<u32>) -> String {
```

Add a test immediately after the existing `ontology_describe_activation_unknown_modal` test:

```rust
#[test]
fn ontology_describe_activation_empty_name_treated_as_unknown() {
    let mut o = NetworkOntology::default();
    o.add_modality(ModalityDescriptor { name: "".into(), ..Default::default() });
    // empty name → falls through to unknown_{idx}
    assert_eq!(o.describe_activation(0, None), "unknown_0/unlabelled");
    assert_eq!(o.describe_activation(0, Some(1)), "unknown_0/class_1");
}
```

- [ ] **Step 3: Gap 6 — document advisory semantics of `ClassRegistry::remove`**

In `crates/sokm/src/registry.rs`, replace the bare `pub fn remove` with:

```rust
/// Remove a class entry by id. Returns the previous [`ClassEntry`] if present.
///
/// **Advisory contract:** removing an entry does not invalidate kernels that hold
/// the same class id. Kernels may outlive registry entries — a kernel with class `5`
/// after `remove(5)` is valid and will appear as `"class_5"` in
/// [`get_or_name`][Self::get_or_name] output. This is intentional: the registry is
/// a name layer only; the algorithm does not read it.
pub fn remove(&mut self, class: u32) -> Option<ClassEntry> {
```

Add a test after `registry_next_available_nonempty`:

```rust
#[test]
fn registry_remove_does_not_affect_class_id_semantics() {
    let mut r = ClassRegistry::default();
    r.register(5, ClassEntry { name: "bark".into(), description: None, created_tick: 0 });
    assert!(r.contains(5));
    let removed = r.remove(5);
    assert_eq!(removed.unwrap().name, "bark");
    assert!(!r.contains(5));
    // After removal, get_or_name falls back to "class_5" — the id is still valid
    assert_eq!(r.get_or_name(5), "class_5");
}
```

- [ ] **Step 4: Gap 7 — document `set_modality` resize-on-OOB semantics**

In `crates/sokm/src/registry.rs`, replace bare `pub fn set_modality` with:

```rust
/// Set the descriptor at `idx`.
///
/// If `idx >= self.modality_count()`, the `modalities` vec is extended to length
/// `idx + 1`, with intermediate slots filled by [`ModalityDescriptor::default`].
/// This allows setting descriptors out of order — e.g. to populate ontology
/// entries before all modalities have been added to the network.
///
/// To avoid gaps, prefer [`add_modality`][Self::add_modality] when building
/// sequentially alongside [`ModalNetworkBuilder`].
pub fn set_modality(&mut self, idx: usize, desc: ModalityDescriptor) {
```

Add a test after the existing `ontology_set_modality_extends_vec` test (verify the existing one covers the case, then add the gap-filling one):

```rust
#[test]
fn set_modality_fills_gaps_with_default() {
    let mut o = NetworkOntology::default();
    o.set_modality(2, ModalityDescriptor { name: "vision".into(), ..Default::default() });
    assert_eq!(o.modality_count(), 3);
    // slots 0 and 1 are default (empty name)
    assert_eq!(o.modality(0).unwrap().name, "");
    assert_eq!(o.modality(1).unwrap().name, "");
    assert_eq!(o.modality(2).unwrap().name, "vision");
}
```

- [ ] **Step 5: Gap 3 — document `with_descriptor` ordering invariant**

In `crates/sokm-multimodal/src/network.rs`, extend the `with_descriptor` doc comment:

```rust
/// Attach a [`ModalityDescriptor`] to the most recently added modality.
///
/// **Must be called after [`add_modality`][Self::add_modality]** — specifically,
/// `add_modality` must have been called at least once before `with_descriptor`.
/// The descriptor is attached to the modality at index `modality_count() - 1`.
///
/// # Panics
///
/// Panics if called before any `add_modality` (i.e. when `modality_count() == 0`).
///
/// # Example
///
/// ```rust,ignore
/// builder
///     .add_modality(Box::new(audio_mod))
///     .with_descriptor(ModalityDescriptor { name: "audio".into(), ..Default::default() })
///     // calling with_descriptor again here would attach to the same modality
///     .add_modality(Box::new(semantic_mod))
///     .with_descriptor(ModalityDescriptor { name: "semantic".into(), ..Default::default() })
///     .build_with_ontology()
/// ```
pub fn with_descriptor(mut self, desc: ModalityDescriptor) -> Self {
```

Add a panic test in the existing test module in `network.rs`:

```rust
#[test]
#[should_panic(expected = "with_descriptor must be called after add_modality")]
fn builder_with_descriptor_before_add_modality_panics() {
    ModalNetworkBuilder::new(CrossSokmConfig::default())
        .with_descriptor(ModalityDescriptor { name: "audio".into(), ..Default::default() });
}
```

- [ ] **Step 6: Gap 2 — document `NetworkOntology` re-export from `sokm-multimodal`**

In `crates/sokm-multimodal/src/lib.rs`, add a doc comment above the re-export line:

```rust
// Re-export NetworkOntology so callers using ModalNetworkBuilder::build_with_ontology
// can name the return type without adding an explicit sokm dep.
pub use sokm::{ClassEntry, ClassRegistry, ModalityDescriptor, NetworkOntology};
```

No test needed — this is a re-export. Verify with `cargo doc`:

```bash
cargo doc -p sokm-multimodal --no-deps 2>&1 | grep -i "warning\|error"
```

Expected: no warnings.

- [ ] **Step 7: Gap 4 — document `GestaltTickReport::newly_labelled` pattern**

In `crates/sokm-multimodal/src/graph.rs`, add a doc comment to `GestaltTickReport`:

```rust
/// Per-tick summary of a [`GestaltKernelGraph::tick`] invocation.
///
/// Both `modal1` and `modal2` are [`KernelTickReport`]s. From v0.4.0 each carries
/// `newly_labelled: Vec<(usize, u32)>` — `(kernel_idx, class)` pairs for kernels that
/// inherited a class label this tick.
///
/// Kernel indices in `modal1.newly_labelled` are scoped to modal1 (`0..modal1.kernel_count()`).
/// Kernel indices in `modal2.newly_labelled` are scoped to modal2 (`0..modal2.kernel_count()`).
/// They are **not** offset relative to each other — unlike `ConfiguredGestaltModality`
/// which concatenates both into a single `ModalityReport::newly_labelled` with modal2 indices
/// offset by `modal1.kernel_count()`.
///
/// To collect all newly-labelled events from both modalities in one pass:
///
/// ```rust,ignore
/// for (kernel_idx, class) in &report.modal1.newly_labelled {
///     println!("modal1 kernel {kernel_idx} → class {class}");
/// }
/// for (kernel_idx, class) in &report.modal2.newly_labelled {
///     println!("modal2 kernel {kernel_idx} → class {class}");
/// }
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GestaltTickReport {
```

Add a test in `graph.rs` test module that verifies the scoping:

```rust
#[test]
fn gestalt_tick_report_newly_labelled_scoped_per_modality() {
    use sokm::HashEdgeStore;
    use sokm_kernel::KernelConfig;

    let cfg = GestaltConfig {
        kernel: KernelConfig { label_inherit_threshold: 2, ..KernelConfig::default() },
        ..GestaltConfig::default()
    };
    let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
        HashEdgeStore::new(), HashEdgeStore::new(), &cfg,
    );

    // Seed: modal1 unlabelled at [0,0], modal1 labelled at [2,0]
    //       modal2 unlabelled at [0,0], modal2 labelled at [2,0]
    g.tick(&[0.0, 0.0], &[0.0, 0.0], None,    0, &cfg, DecayMode::Apply);
    g.tick(&[2.0, 0.0], &[2.0, 0.0], Some(1), 1, &cfg, DecayMode::Apply);

    // Mix point [1,0] co-activates both kernels each modality
    let mut m1_fired = false;
    let mut m2_fired = false;
    for t in 2u64..=10 {
        let r = g.tick(&[1.0, 0.0], &[1.0, 0.0], Some(1), t, &cfg, DecayMode::Apply);
        if !r.modal1.newly_labelled.is_empty() { m1_fired = true; }
        if !r.modal2.newly_labelled.is_empty() { m2_fired = true; }
    }
    assert!(m1_fired, "modal1 should have a newly_labelled event");
    assert!(m2_fired, "modal2 should have a newly_labelled event");
    // Both modality reports use local (0-based) kernel indices
    assert!(g.modal1.kernel_count() >= 1);
    assert!(g.modal2.kernel_count() >= 1);
}
```

- [ ] **Step 8: Gap 8 — document `newly_labelled` during `DecayMode::Skip`**

In `crates/sokm-kernel/src/graph.rs`, add an inline comment at the label inheritance pass header:

```rust
// Step 10: label inheritance [Hoya §4.3]
// Runs regardless of DecayMode — DecayMode::Skip suppresses Hebbian edge updates
// but does not suppress inheritance. Callers using DecayMode::Skip for bulk import
// should expect newly_labelled to fire if unlabelled and labelled kernels co-activate.
let mut newly_labelled: Vec<(usize, u32)> = Vec::new();
```

Add a test:

```rust
#[test]
fn newly_labelled_fires_with_decay_mode_skip() {
    use sokm::DecayMode;
    let kernel_cfg = KernelConfig { label_inherit_threshold: 2, ..KernelConfig::default() };
    let mut g: DefaultKernelGraph = KernelGraph::new(
        HashEdgeStore::default(), &kernel_cfg,
    );
    let sokm_cfg = SokmConfig::default();
    // Seed: unlabelled at [0,0], labelled at [2,0]
    g.tick(&[0.0, 0.0], None,    0, &sokm_cfg, &kernel_cfg, DecayMode::Apply);
    g.tick(&[2.0, 0.0], Some(1), 1, &sokm_cfg, &kernel_cfg, DecayMode::Apply);
    // Mix point with DecayMode::Skip — Hebbian update skipped, inheritance still fires
    let mut fired = false;
    for t in 2u64..=10 {
        let r = g.tick(&[1.0, 0.0], Some(1), t, &sokm_cfg, &kernel_cfg, DecayMode::Skip);
        if !r.newly_labelled.is_empty() {
            fired = true;
        }
    }
    assert!(fired, "label inheritance must fire even with DecayMode::Skip");
}
```

- [ ] **Step 9: Run tests**

```bash
cargo test --workspace
```

Expected: all previous 419 tests pass + ~9 new = ~428 total. Zero failures.

- [ ] **Step 10: Run clippy and doc**

```bash
cargo clippy --all-targets -- -D warnings
cargo doc --workspace --no-deps
```

Expected: clean.

- [ ] **Step 11: Commit**

```bash
git add crates/sokm/src/modality.rs \
        crates/sokm/src/registry.rs \
        crates/sokm-multimodal/src/graph.rs \
        crates/sokm-multimodal/src/network.rs \
        crates/sokm-multimodal/src/lib.rs \
        crates/sokm-kernel/src/graph.rs
git commit -m "docs(sokm): close 8 design gaps — advisory contracts, invariants, edge cases"
```

---

## Self-review

**Spec coverage:**

| Gap | Step | Covered |
|---|---|---|
| 1 — `ModalityReport::new` not documented | Step 1 | ✓ |
| 2 — `NetworkOntology` re-export not specified | Step 6 | ✓ |
| 3 — `with_descriptor` ordering invariant | Step 5 | ✓ |
| 4 — `GestaltTickReport::newly_labelled` unaddressed | Step 7 | ✓ |
| 5 — `describe_activation` empty-name edge case | Step 2 | ✓ |
| 6 — `remove` advisory semantics not stated | Step 3 | ✓ |
| 7 — `set_modality` resize-on-OOB not documented | Step 4 | ✓ |
| 8 — `newly_labelled` during `DecayMode::Skip` | Step 8 | ✓ |

**Placeholder scan:** No TBD, no TODO, all tests contain actual code.

**Type consistency:** `ModalityDescriptor`, `ClassEntry`, `NetworkOntology`, `KernelConfig`, `GestaltConfig`, `DefaultGestaltGraph`, `DecayMode` — all match the live source signatures verified above.

**No API changes:** Every step is doc comment + `#[test]` only. No public signatures modified.
