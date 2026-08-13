use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ClassEntry {
    pub name: String,
    pub description: Option<String>,
    pub created_tick: u64,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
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
        self.entries
            .iter()
            .find(|(_, e)| e.name == name)
            .map(|(&c, _)| c)
    }

    /// Next unoccupied class id.
    ///
    /// - Empty registry → `Some(0)`.
    /// - Max id `== u32::MAX` → `None` (no next id available without collision).
    pub fn next_available(&self) -> Option<u32> {
        match self.entries.keys().max() {
            None => Some(0),
            Some(&m) => m.checked_add(1),
        }
    }

    /// Remove a class entry by id. Returns the previous [`ClassEntry`] if present.
    ///
    /// **Advisory contract:** removing an entry does not invalidate kernels that hold
    /// the same class id. Kernels may outlive registry entries — a kernel with class `5`
    /// after `remove(5)` is valid and will appear as `"class_5"` in
    /// [`get_or_name`][Self::get_or_name] output. This is intentional: the registry is
    /// a name layer only; the algorithm does not read it.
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

/// Key for a directed cross-modal class equivalence declaration.
///
/// `(src_modal, src_class) → (dst_modal, dst_class)` means: when `require_class_match`
/// is enabled, a kernel in `src_modal` with class `src_class` is considered equivalent
/// to a kernel in `dst_modal` with class `dst_class` for cross-edge strengthening.
///
/// Directed: declaring `(0, 1, 1, 2)` does not imply `(1, 2, 0, 1)`.
/// Callers wanting symmetric alignment call `declare` twice.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ClassAlignmentKey {
    pub src_modal: usize,
    pub src_class: u32,
    pub dst_modal: usize,
    pub dst_class: u32,
}

/// Directed cross-modal class equivalence table.
///
/// Advisory — no algorithm state. Owned by the caller (e.g. alongside `NetworkOntology`).
/// Serialized independently.
///
/// # Directed semantics
/// `declare(src_modal, src_class, dst_modal, dst_class)` declares one directed equivalence.
/// For bidirectional alignment, call `declare` twice with arguments swapped.
/// This mirrors the directed cross-edge model: `connect(a, b)` and `connect(b, a)` are separate.
///
/// # Stale entries after reclassify
/// If class ids are renumbered in one modality, alignment entries referencing the old id
/// become stale. The caller must re-declare alignment after reclassify — cascade-update
/// is not performed automatically.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ClassAlignment {
    pairs: HashSet<ClassAlignmentKey>,
}

impl ClassAlignment {
    /// Declare a directed equivalence: `src_class` in `src_modal` aligns with
    /// `dst_class` in `dst_modal`. Idempotent.
    pub fn declare(&mut self, src_modal: usize, src_class: u32, dst_modal: usize, dst_class: u32) {
        self.pairs.insert(ClassAlignmentKey {
            src_modal,
            src_class,
            dst_modal,
            dst_class,
        });
    }

    /// Remove a previously declared equivalence. No-op if not present.
    pub fn remove(&mut self, src_modal: usize, src_class: u32, dst_modal: usize, dst_class: u32) {
        self.pairs.remove(&ClassAlignmentKey {
            src_modal,
            src_class,
            dst_modal,
            dst_class,
        });
    }

    /// Returns true if `src_class` in `src_modal` is declared equivalent to
    /// `dst_class` in `dst_modal`.
    #[must_use]
    pub fn aligned(
        &self,
        src_modal: usize,
        src_class: u32,
        dst_modal: usize,
        dst_class: u32,
    ) -> bool {
        self.pairs.contains(&ClassAlignmentKey {
            src_modal,
            src_class,
            dst_modal,
            dst_class,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Iterate all declared equivalences.
    pub fn iter(&self) -> impl Iterator<Item = &ClassAlignmentKey> {
        self.pairs.iter()
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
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
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct NetworkOntology {
    pub modalities: Vec<ModalityDescriptor>,
    classes: Vec<ClassRegistry>,
}

impl NetworkOntology {
    /// Push a descriptor and return its index (mirrors `ModalNetwork::add_modality`).
    pub fn add_modality(&mut self, desc: ModalityDescriptor) -> usize {
        let idx = self.modalities.len();
        self.modalities.push(desc);
        self.classes.push(ClassRegistry::default());
        idx
    }

    /// Set the descriptor at `idx`.
    ///
    /// If `idx >= self.modality_count()`, the `modalities` vec is extended to length
    /// `idx + 1`, with intermediate slots filled by [`ModalityDescriptor::default`].
    /// This allows setting descriptors out of order — e.g. to populate ontology
    /// entries before all modalities have been added to the network.
    ///
    /// To avoid gaps, prefer [`add_modality`][Self::add_modality] when building
    /// sequentially alongside `ModalNetworkBuilder`.
    pub fn set_modality(&mut self, idx: usize, desc: ModalityDescriptor) {
        if idx >= self.modalities.len() {
            self.modalities
                .resize_with(idx + 1, ModalityDescriptor::default);
            self.classes.resize_with(idx + 1, ClassRegistry::default);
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
        self.modalities
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    /// Per-modality class registry for `modal_idx`.
    ///
    /// Returns an empty fallback registry (no panic) when `modal_idx` is out of range.
    /// This matches `describe_activation`'s contract: out-of-range modality → graceful fallback.
    pub fn classes_for(&self, modal_idx: usize) -> &ClassRegistry {
        static EMPTY: std::sync::OnceLock<ClassRegistry> = std::sync::OnceLock::new();
        self.classes
            .get(modal_idx)
            .unwrap_or_else(|| EMPTY.get_or_init(ClassRegistry::default))
    }

    pub fn classes_for_mut(&mut self, modal_idx: usize) -> &mut ClassRegistry {
        // Extend if needed — same gap-fill contract as set_modality.
        if modal_idx >= self.classes.len() {
            self.classes
                .resize_with(modal_idx + 1, ClassRegistry::default);
            self.modalities
                .resize_with(modal_idx + 1, ModalityDescriptor::default);
        }
        &mut self.classes[modal_idx]
    }

    /// Human-readable label for an activation: `"audio/bark"`, `"audio/unlabelled"`,
    /// `"unknown_2/bark"`.
    ///
    /// Never panics — out-of-range `modal_idx` produces `"unknown_{modal_idx}/..."`.
    /// A descriptor with an empty `name` field is treated identically to a missing
    /// descriptor: both produce `"unknown_{modal_idx}/..."`.
    ///
    /// | `modal_idx` | `kernel_class` | descriptor name | output |
    /// |---|---|---|---|
    /// | valid | `Some(c)` | registered | `"{name}/{class_name}"` |
    /// | valid | `Some(c)` | unregistered class | `"{name}/class_{c}"` |
    /// | valid | `None` | any | `"{name}/unlabelled"` |
    /// | valid | any | `""` (empty) | `"unknown_{idx}/..."` |
    /// | out of range | any | — | `"unknown_{idx}/..."` |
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
            Some(c) => self.classes_for(modal_idx).get_or_name(c),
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
        r.register(
            1,
            ClassEntry {
                name: "facts".into(),
                description: None,
                created_tick: 0,
            },
        );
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
        r.register(
            3,
            ClassEntry {
                name: "tasks".into(),
                description: None,
                created_tick: 0,
            },
        );
        assert_eq!(r.class_for_name("tasks"), Some(3));
        assert_eq!(r.class_for_name("missing"), None);
    }

    #[test]
    fn registry_next_available_empty() {
        assert_eq!(ClassRegistry::default().next_available(), Some(0));
    }

    #[test]
    fn registry_next_available_nonempty() {
        let mut r = ClassRegistry::default();
        r.register(
            5,
            ClassEntry {
                name: "x".into(),
                description: None,
                created_tick: 0,
            },
        );
        assert_eq!(r.next_available(), Some(6));
    }

    #[test]
    fn registry_next_available_saturated() {
        let mut r = ClassRegistry::default();
        r.register(
            u32::MAX,
            ClassEntry {
                name: "last".into(),
                description: None,
                created_tick: 0,
            },
        );
        assert_eq!(r.next_available(), None);
    }

    #[test]
    fn ontology_add_and_iter() {
        let mut o = NetworkOntology::default();
        let idx = o.add_modality(ModalityDescriptor {
            name: "audio".into(),
            ..Default::default()
        });
        assert_eq!(idx, 0);
        assert_eq!(o.modality_count(), 1);
        let pairs: Vec<_> = o.iter().collect();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].1.name, "audio");
    }

    #[test]
    fn ontology_modality_by_name() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor {
            name: "audio".into(),
            ..Default::default()
        });
        o.add_modality(ModalityDescriptor {
            name: "semantic".into(),
            ..Default::default()
        });
        let (idx, _) = o.modality_by_name("semantic").unwrap();
        assert_eq!(idx, 1);
        assert!(o.modality_by_name("vision").is_none());
    }

    #[test]
    fn ontology_describe_activation_named() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor {
            name: "audio".into(),
            ..Default::default()
        });
        o.classes_for_mut(0).register(
            3,
            ClassEntry {
                name: "bark".into(),
                description: None,
                created_tick: 0,
            },
        );
        assert_eq!(o.describe_activation(0, Some(3)), "audio/bark");
    }

    #[test]
    fn ontology_describe_activation_unlabelled() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor {
            name: "audio".into(),
            ..Default::default()
        });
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
        o.set_modality(
            2,
            ModalityDescriptor {
                name: "vision".into(),
                ..Default::default()
            },
        );
        assert_eq!(o.modality_count(), 3);
        assert_eq!(o.modality(2).unwrap().name, "vision");
        assert_eq!(o.modality(0).unwrap().name, ""); // default-filled gaps
    }

    #[test]
    fn registry_remove_does_not_affect_class_id_semantics() {
        let mut r = ClassRegistry::default();
        r.register(
            5,
            ClassEntry {
                name: "bark".into(),
                description: None,
                created_tick: 0,
            },
        );
        assert!(r.contains(5));
        let removed = r.remove(5);
        assert_eq!(removed.unwrap().name, "bark");
        assert!(!r.contains(5));
        // After removal, get_or_name falls back to "class_5" — the id is still valid
        assert_eq!(r.get_or_name(5), "class_5");
    }

    #[test]
    fn set_modality_fills_gaps_with_default() {
        let mut o = NetworkOntology::default();
        o.set_modality(
            2,
            ModalityDescriptor {
                name: "vision".into(),
                ..Default::default()
            },
        );
        assert_eq!(o.modality_count(), 3);
        // slots 0 and 1 are default (empty name)
        assert_eq!(o.modality(0).unwrap().name, "");
        assert_eq!(o.modality(1).unwrap().name, "");
        assert_eq!(o.modality(2).unwrap().name, "vision");
    }

    #[test]
    fn ontology_describe_activation_empty_name_treated_as_unknown() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor {
            name: "".into(),
            ..Default::default()
        });
        // empty name → falls through to unknown_{idx}
        assert_eq!(o.describe_activation(0, None), "unknown_0/unlabelled");
        assert_eq!(o.describe_activation(0, Some(1)), "unknown_0/class_1");
    }

    #[test]
    fn per_modality_registry_independent() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor {
            name: "audio".into(),
            ..Default::default()
        });
        o.add_modality(ModalityDescriptor {
            name: "semantic".into(),
            ..Default::default()
        });
        o.classes_for_mut(0).register(
            1,
            ClassEntry {
                name: "bark".into(),
                description: None,
                created_tick: 0,
            },
        );
        o.classes_for_mut(1).register(
            1,
            ClassEntry {
                name: "vehicle".into(),
                description: None,
                created_tick: 0,
            },
        );
        // Same class id, different names per modality — independent namespaces.
        assert_eq!(o.classes_for(0).get_or_name(1), "bark");
        assert_eq!(o.classes_for(1).get_or_name(1), "vehicle");
    }

    #[test]
    fn classes_for_out_of_range_returns_empty_registry() {
        let o = NetworkOntology::default();
        // No modalities registered — out-of-range access returns empty fallback, no panic.
        assert_eq!(o.classes_for(99).get_or_name(1), "class_1");
    }

    #[test]
    fn describe_activation_routes_to_modality_registry() {
        let mut o = NetworkOntology::default();
        o.add_modality(ModalityDescriptor {
            name: "audio".into(),
            ..Default::default()
        });
        o.add_modality(ModalityDescriptor {
            name: "semantic".into(),
            ..Default::default()
        });
        o.classes_for_mut(0).register(
            1,
            ClassEntry {
                name: "bark".into(),
                description: None,
                created_tick: 0,
            },
        );
        o.classes_for_mut(1).register(
            1,
            ClassEntry {
                name: "vehicle".into(),
                description: None,
                created_tick: 0,
            },
        );
        // Each modality resolves class 1 from its own registry.
        assert_eq!(o.describe_activation(0, Some(1)), "audio/bark");
        assert_eq!(o.describe_activation(1, Some(1)), "semantic/vehicle");
    }

    #[test]
    fn set_modality_gap_fill_also_fills_classes() {
        let mut o = NetworkOntology::default();
        o.set_modality(
            2,
            ModalityDescriptor {
                name: "vision".into(),
                ..Default::default()
            },
        );
        // Gap-filled slots 0 and 1 must have empty registries, not panic.
        assert_eq!(o.classes_for(0).get_or_name(1), "class_1");
        assert_eq!(o.classes_for(2).get_or_name(1), "class_1");
    }

    #[test]
    fn alignment_declare_and_aligned() {
        let mut a = ClassAlignment::default();
        a.declare(0, 1, 1, 2);
        assert!(a.aligned(0, 1, 1, 2));
        // Directed — reverse not declared.
        assert!(!a.aligned(1, 2, 0, 1));
    }

    #[test]
    fn alignment_undeclared_returns_false() {
        let a = ClassAlignment::default();
        assert!(!a.aligned(0, 1, 1, 2));
    }

    #[test]
    fn alignment_declare_twice_is_idempotent() {
        let mut a = ClassAlignment::default();
        a.declare(0, 1, 1, 2);
        a.declare(0, 1, 1, 2);
        assert_eq!(a.len(), 1);
    }

    #[test]
    fn alignment_remove_works() {
        let mut a = ClassAlignment::default();
        a.declare(0, 1, 1, 2);
        assert!(a.aligned(0, 1, 1, 2));
        a.remove(0, 1, 1, 2);
        assert!(!a.aligned(0, 1, 1, 2));
    }

    #[test]
    fn alignment_is_empty_and_len() {
        let mut a = ClassAlignment::default();
        assert!(a.is_empty());
        a.declare(0, 1, 1, 2);
        assert_eq!(a.len(), 1);
        assert!(!a.is_empty());
    }
}
