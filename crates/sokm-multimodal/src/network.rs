use std::collections::HashMap;

use sokm::{
    ClassAlignment, ModalInput, Modality, ModalityDescriptor, ModalityReport, NetworkOntology,
};

use crate::config::CrossSokmConfig;
use crate::cross::{CrossEdgeStore, CrossStore, cross_propagate_soft, cross_strengthen_deltas};

/// Per-tick summary for the full network.
#[derive(Clone)]
pub struct NetworkTickReport {
    /// One report per modality, in registration order.
    pub modalities: Vec<ModalityReport>,
    /// Total cross-modal pairs strengthened this tick, summed over all edges.
    pub cross_strengthened: usize,
    /// Total cross-modal edges pruned this tick, summed over all edges.
    pub cross_pruned: usize,
    /// All label inheritance events this tick: `(modal_idx, kernel_idx, class)`.
    pub newly_labelled: Vec<(usize, usize, u32)>,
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
    /// Per-modality high-water mark for `event_time`.
    ///
    /// `tick()` asserts (debug builds only) that each call's `event_time` is
    /// ≥ the previous value. Backward time is not a hard error because wall-clock
    /// sources can briefly regress on NTP adjustments, but it silently breaks
    /// `prune_inactive` — edges may be pruned too early or retained past expiry.
    /// After a `ModalNetworkBuilder` rebuild, this resets to 0; the first tick
    /// after rebuild always passes.
    last_event_time: Vec<u64>,
    /// Optional cross-modal class alignment table.
    /// When `Some`, `cross_strengthen_deltas` consults it for declared equivalences
    /// when `require_class_match` is enabled.
    /// `None` = disabled (default) — raw class id equality only.
    alignment: Option<ClassAlignment>,
}

impl ModalNetwork {
    pub fn new(cross_cfg: CrossSokmConfig) -> Self {
        Self {
            modalities: Vec::new(),
            cross: HashMap::new(),
            cross_cfg,
            last_event_time: Vec::new(),
            alignment: None,
        }
    }

    /// Register a modality. Returns its index.
    pub fn add_modality(&mut self, modality: Box<dyn Modality>) -> usize {
        let idx = self.modalities.len();
        self.modalities.push(modality);
        self.last_event_time.push(0);
        idx
    }

    /// Add a directed cross-edge store from `src` to `dst`.
    ///
    /// # Errors
    /// Returns `Err` if `src` or `dst` is out of bounds, or if the edge is already registered.
    pub fn connect(&mut self, src: usize, dst: usize) -> Result<(), NetworkBuildError> {
        if src >= self.modalities.len() {
            return Err(NetworkBuildError::CrossEdgeSrcOutOfBounds {
                src,
                modality_count: self.modalities.len(),
            });
        }
        if dst >= self.modalities.len() {
            return Err(NetworkBuildError::CrossEdgeDstOutOfBounds {
                dst,
                modality_count: self.modalities.len(),
            });
        }
        if self.cross.contains_key(&(src, dst)) {
            return Err(NetworkBuildError::CrossEdgeAlreadyRegistered { src, dst });
        }
        self.cross.insert((src, dst), CrossEdgeStore::new());
        Ok(())
    }

    pub fn modality_count(&self) -> usize {
        self.modalities.len()
    }

    /// Number of trained cross-modal edges from `src` to `dst`.
    /// Returns 0 if the edge is not registered OR if the edge is registered but untrained.
    /// Use `has_connection` to distinguish the two cases.
    pub fn cross_edge_count(&self, src: usize, dst: usize) -> usize {
        self.cross
            .get(&(src, dst))
            .map(|c| c.edge_count())
            .unwrap_or(0)
    }

    /// Returns true if a directed cross edge from `src` to `dst` is registered.
    pub fn has_connection(&self, src: usize, dst: usize) -> bool {
        self.cross.contains_key(&(src, dst))
    }

    /// Set the cross-modal class alignment table.
    /// Pass `None` to disable alignment lookup (raw equality only).
    pub fn set_alignment(&mut self, alignment: Option<ClassAlignment>) {
        self.alignment = alignment;
    }

    /// Borrow the current alignment table, if any.
    pub fn alignment(&self) -> Option<&ClassAlignment> {
        self.alignment.as_ref()
    }

    /// Iterate over all registered directed edges as `(src, dst)` pairs.
    /// Order is unspecified (HashMap iteration).
    pub fn connections(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.cross.keys().copied()
    }

    /// Borrow the `CrossEdgeStore` for the directed edge `src → dst`.
    /// Returns `None` if the edge is not registered.
    pub fn cross_store(&self, src: usize, dst: usize) -> Option<&CrossEdgeStore> {
        self.cross.get(&(src, dst))
    }

    /// Number of kernels in modality `idx`.
    /// # Panics
    /// Panics if `idx >= modality_count()`.
    pub fn kernel_count(&self, idx: usize) -> usize {
        self.modalities[idx].kernel_count()
    }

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
        assert_eq!(
            xs.len(),
            self.modalities.len(),
            "xs length must match modality count"
        );
        assert_eq!(
            inputs.len(),
            self.modalities.len(),
            "inputs length must match modality count"
        );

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
        let reports: Vec<ModalityReport> = self
            .modalities
            .iter_mut()
            .zip(xs.iter().zip(inputs.iter()))
            .map(|(m, (x, input))| m.tick(x, input))
            .collect();

        let newly_labelled: Vec<(usize, usize, u32)> = reports
            .iter()
            .enumerate()
            .flat_map(|(modal_idx, r)| {
                r.newly_labelled
                    .iter()
                    .map(move |&(kernel_idx, class)| (modal_idx, kernel_idx, class))
            })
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
                src,
                dst,
                self.alignment.as_ref(),
            );
            total_strengthened += deltas.len();

            // Timestamp anchored to src's event_time — the edge is driven by the src
            // modality's clock.
            let t = inputs[src].event_time;
            cross.strengthen(&deltas, &self.cross_cfg, t);
            cross.scale_all(decay_factor);

            let pruned_w = cross.prune_below(self.cross_cfg.min_weight);
            let pruned_i = if let Some(p1) = self.cross_cfg.p1 {
                cross.prune_inactive(t, p1)
            } else {
                0
            };
            total_pruned += pruned_w + pruned_i;
        }

        NetworkTickReport {
            modalities: reports,
            cross_strengthened: total_strengthened,
            cross_pruned: total_pruned,
            newly_labelled,
        }
    }

    /// Compact modality at `idx`, reindexing all cross edges that reference it.
    ///
    /// Must only be called between ticks.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= modality_count()`.
    pub fn compact(&mut self, idx: usize) {
        // Compute cross-edge weight hints for modality idx.
        // hints[k] = sum of all cross-edge weights incident to kernel k in modality idx.
        let n = self.modalities[idx].kernel_count();
        // Each modality has its own clock — last_event_time[idx] is the per-modality tick.
        let current_tick = self.last_event_time[idx];
        let mut hints = vec![0.0f64; n];
        for (&(src, dst), cross) in &self.cross {
            if src == idx {
                for (k, hint) in hints.iter_mut().enumerate() {
                    *hint += cross.targets(k).iter().map(|(_, w)| *w).sum::<f64>();
                }
            }
            if dst == idx {
                for (k, hint) in hints.iter_mut().enumerate() {
                    *hint += cross.sources(k).iter().map(|(_, w)| *w).sum::<f64>();
                }
            }
        }

        // Build identity maps for unchanged modalities before compacting idx.
        let identity: Vec<Vec<Option<usize>>> = self
            .modalities
            .iter()
            .map(|m| (0..m.kernel_count()).map(Some).collect())
            .collect();

        let map = self.modalities[idx].compact_with_importance(&hints, current_tick);

        for (&(src, dst), cross) in self.cross.iter_mut() {
            match (src == idx, dst == idx) {
                (true, false) => cross.reindex(&map, &identity[dst]),
                (false, true) => cross.reindex(&identity[src], &map),
                (true, true) => cross.reindex(&map, &map),
                (false, false) => {}
            }
        }
    }

    /// Run a maintenance pass across all modalities, reindexing cross edges.
    ///
    /// For each modality: compact extinct kernels, then merge redundant ones if
    /// `merge_similar` is configured. Cross edges are reindexed after all modalities
    /// have been maintained.
    ///
    /// No-op when no modality has `merge_similar` configured.
    /// Must only be called between ticks.
    pub fn maintain(&mut self) {
        // Collect identity maps upfront — needed for modalities that don't change.
        let mut maps: Vec<Vec<Option<usize>>> = self
            .modalities
            .iter()
            .map(|m| (0..m.kernel_count()).map(Some).collect())
            .collect();

        // Run maintain on each modality; replace identity map if structural change occurred.
        for (i, modality) in self.modalities.iter_mut().enumerate() {
            let map = modality.maintain();
            if !map.is_empty() {
                maps[i] = map;
            }
        }

        // Reindex all cross edges using the collected maps.
        for (&(src, dst), cross) in self.cross.iter_mut() {
            cross.reindex(&maps[src], &maps[dst]);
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
        result.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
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
        assert!(
            path.len() >= 2,
            "path must contain at least two modality indices"
        );

        let mut current: Vec<(usize, f64)> = self.modalities[path[0]].score(x);

        for window in path.windows(2) {
            let (src, dst) = (window[0], window[1]);
            let cross = match self.cross.get(&(src, dst)) {
                Some(c) => c,
                None => return Vec::new(),
            };
            current = cross_propagate_soft(cross, &current, self.cross_cfg.gamma);
        }

        current.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        current
    }
}

/// Error returned by [`ModalNetworkBuilder::build`] and [`ModalNetwork::connect`].
#[derive(Debug)]
#[allow(clippy::enum_variant_names)]
pub enum NetworkBuildError {
    CrossEdgeSrcOutOfBounds { src: usize, modality_count: usize },
    CrossEdgeDstOutOfBounds { dst: usize, modality_count: usize },
    CrossEdgeAlreadyRegistered { src: usize, dst: usize },
}

impl std::fmt::Display for NetworkBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CrossEdgeSrcOutOfBounds {
                src,
                modality_count,
            } => {
                write!(
                    f,
                    "cross edge src index {src} out of bounds (modality_count={modality_count})"
                )
            }
            Self::CrossEdgeDstOutOfBounds {
                dst,
                modality_count,
            } => {
                write!(
                    f,
                    "cross edge dst index {dst} out of bounds (modality_count={modality_count})"
                )
            }
            Self::CrossEdgeAlreadyRegistered { src, dst } => {
                write!(f, "cross edge ({src}, {dst}) already registered")
            }
        }
    }
}

impl std::error::Error for NetworkBuildError {}

/// Builder for reconstructing a `ModalNetwork` from independently serialised components.
pub struct ModalNetworkBuilder {
    network: ModalNetwork,
    ontology: NetworkOntology,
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
    ///     .add_modality(Box::new(semantic_mod))
    ///     .with_descriptor(ModalityDescriptor { name: "semantic".into(), ..Default::default() })
    ///     .build_with_ontology()
    /// ```
    pub fn with_descriptor(mut self, desc: ModalityDescriptor) -> Self {
        assert!(
            self.network.modality_count() > 0,
            "with_descriptor must be called after add_modality"
        );
        let idx = self.network.modality_count() - 1;
        self.ontology.set_modality(idx, desc);
        self
    }

    /// Restore a previously serialised cross edge store between `src` and `dst`.
    pub fn restore_cross(mut self, src: usize, dst: usize, store: CrossEdgeStore) -> Self {
        self.network.cross.insert((src, dst), store);
        self
    }

    #[must_use = "builder result must be used"]
    pub fn build(self) -> Result<ModalNetwork, NetworkBuildError> {
        let count = self.network.modalities.len();
        for &(src, dst) in self.network.cross.keys() {
            if src >= count {
                return Err(NetworkBuildError::CrossEdgeSrcOutOfBounds {
                    src,
                    modality_count: count,
                });
            }
            if dst >= count {
                return Err(NetworkBuildError::CrossEdgeDstOutOfBounds {
                    dst,
                    modality_count: count,
                });
            }
        }
        Ok(self.network)
    }

    /// Build and return both the network and its ontology.
    #[must_use = "builder result must be used"]
    pub fn build_with_ontology(self) -> Result<(ModalNetwork, NetworkOntology), NetworkBuildError> {
        let Self { network, ontology } = self;
        let built = ModalNetworkBuilder {
            network,
            ontology: NetworkOntology::default(),
        }
        .build()?;
        Ok((built, ontology))
    }
}

#[cfg(test)]
mod tests {
    use sokm::{HashEdgeStore, ModalInput};
    use sokm_kernel::ConfiguredModality;
    use static_assertions::assert_impl_all;

    use crate::config::{CrossSokmConfig, GestaltConfig};
    use crate::network::{ModalNetwork, ModalNetworkBuilder, NetworkTickReport};

    assert_impl_all!(ModalNetwork: Send, Sync);

    fn make_modality() -> ConfiguredModality<HashEdgeStore<usize>> {
        let cfg = GestaltConfig::default();
        ConfiguredModality::new(HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())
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
        net.connect(a, b).unwrap();
        // edge a→b exists, b→a does not
        assert_eq!(net.cross_edge_count(a, b), 0); // empty store, no trained edges
        assert_eq!(net.cross_edge_count(b, a), 0); // b→a not registered — returns 0
    }

    #[test]
    fn connect_out_of_bounds_returns_err() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        net.add_modality(Box::new(make_modality()));
        let result = net.connect(0, 99); // 99 out of bounds
        assert!(result.is_err());
        let msg = format!("{}", result.err().unwrap());
        assert!(msg.contains("99"), "error should mention bad index: {msg}");
    }

    #[test]
    fn connect_duplicate_returns_err() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b).unwrap();
        let result = net.connect(a, b); // duplicate
        assert!(result.is_err());
        let msg = format!("{}", result.err().unwrap());
        assert!(
            msg.contains("already registered"),
            "error should mention 'already registered': {msg}"
        );
    }

    #[test]
    fn has_connection_distinguishes_registered_from_absent() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b).unwrap();
        assert!(net.has_connection(a, b));
        assert!(!net.has_connection(b, a)); // directed — reverse not registered
    }

    #[test]
    fn connections_returns_all_registered_edges() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        let c = net.add_modality(Box::new(make_modality()));
        net.connect(a, b).unwrap();
        net.connect(b, c).unwrap();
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
            ModalInput {
                class: Some(0),
                event_time: 0,
            },
            ModalInput {
                class: Some(0),
                event_time: 0,
            },
        ];
        let report: NetworkTickReport = net.tick(&[xs[0].as_slice(), xs[1].as_slice()], &inputs);
        assert_eq!(report.modalities.len(), 2);
    }

    #[test]
    #[should_panic(expected = "xs length")]
    fn tick_wrong_xs_length_panics() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        net.add_modality(Box::new(make_modality()));
        net.add_modality(Box::new(make_modality()));
        let inputs = [
            ModalInput {
                class: None,
                event_time: 0,
            },
            ModalInput {
                class: None,
                event_time: 0,
            },
        ];
        net.tick(&[&[1.0f64][..]], &inputs); // only 1 xs for 2 modalities
    }

    #[test]
    fn tick_cross_strengthen_fires_on_co_activation() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b).unwrap();

        // Tick repeatedly with same class to grow kernels and form cross edges.
        for t in 0..10u64 {
            let inputs = [
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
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
        let inputs = [ModalInput {
            class: None,
            event_time: 42,
        }];
        let report = net.tick(&[&[1.0f64]], &inputs);
        assert_eq!(report.modalities[0].event_time, 42);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "event_time must be non-decreasing")]
    fn tick_backward_event_time_panics_in_debug() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        net.add_modality(Box::new(make_modality()));

        // First tick at t=10 sets the high-water mark.
        net.tick(
            &[&[1.0f64]],
            &[ModalInput {
                class: None,
                event_time: 10,
            }],
        );

        // Second tick at t=5 (backward) must fire the debug_assert.
        net.tick(
            &[&[1.0f64]],
            &[ModalInput {
                class: None,
                event_time: 5,
            }],
        );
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
        net.connect(a, b).unwrap();

        for t in 0..15u64 {
            let inputs = [
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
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
        net.connect(a, b).unwrap();
        net.connect(b, c).unwrap();

        for t in 0..20u64 {
            let inputs = [
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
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
        net.connect(a, b).unwrap();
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
        net.connect(a, b).unwrap();

        for t in 0..15u64 {
            let inputs = [
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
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
            .build()
            .expect("valid indices");

        assert_eq!(net.modality_count(), 2);
        assert_eq!(net.cross_edge_count(0, 1), 0);
    }

    #[test]
    fn builder_restore_cross_src_out_of_bounds_returns_err() {
        use crate::cross::CrossEdgeStore;

        let result = ModalNetworkBuilder::new(make_cross_cfg())
            .add_modality(Box::new(make_modality()))
            .restore_cross(99, 0, CrossEdgeStore::new())
            .build();
        assert!(result.is_err());
        let msg = format!("{}", result.err().unwrap());
        assert!(
            msg.contains("99"),
            "error should mention the bad index: {msg}"
        );
    }

    #[test]
    fn builder_restore_cross_dst_out_of_bounds_returns_err() {
        use crate::cross::CrossEdgeStore;

        let result = ModalNetworkBuilder::new(make_cross_cfg())
            .add_modality(Box::new(make_modality()))
            .restore_cross(0, 99, CrossEdgeStore::new())
            .build();
        assert!(result.is_err());
        let msg = format!("{}", result.err().unwrap());
        assert!(
            msg.contains("99"),
            "error should mention the bad index: {msg}"
        );
    }

    #[test]
    fn network_tick_report_newly_labelled_empty_by_default() {
        // label_inherit_threshold defaults to u32::MAX (disabled) — no inheritance fires
        let mut net = ModalNetwork::new(CrossSokmConfig::default());
        net.add_modality(Box::new(make_modality()));
        net.add_modality(Box::new(make_modality()));
        net.connect(0, 1).unwrap();
        let report = net.tick(
            &[&[1.0, 0.0], &[0.0, 1.0]],
            &[
                ModalInput {
                    class: Some(1),
                    event_time: 0,
                },
                ModalInput {
                    class: Some(1),
                    event_time: 0,
                },
            ],
        );
        assert!(report.newly_labelled.is_empty());
    }

    #[test]
    #[should_panic(expected = "with_descriptor must be called after add_modality")]
    fn builder_with_descriptor_before_add_modality_panics() {
        use sokm::ModalityDescriptor;
        ModalNetworkBuilder::new(make_cross_cfg()).with_descriptor(ModalityDescriptor {
            name: "audio".into(),
            ..Default::default()
        });
    }

    #[test]
    fn builder_with_descriptor_and_build_with_ontology() {
        use sokm::ModalityDescriptor;
        let (net, ontology) = ModalNetworkBuilder::new(CrossSokmConfig::default())
            .add_modality(Box::new(make_modality()))
            .with_descriptor(ModalityDescriptor {
                name: "audio".into(),
                ..Default::default()
            })
            .add_modality(Box::new(make_modality()))
            .with_descriptor(ModalityDescriptor {
                name: "semantic".into(),
                ..Default::default()
            })
            .build_with_ontology()
            .expect("valid build");
        assert_eq!(net.modality_count(), 2);
        assert_eq!(ontology.modality(0).unwrap().name, "audio");
        assert_eq!(ontology.modality(1).unwrap().name, "semantic");
        assert_eq!(ontology.describe_activation(0, None), "audio/unlabelled");
    }

    // ── compact correctness ───────────────────────────────────────────────

    fn cross_edges_in_bounds(net: &ModalNetwork, idx: usize) -> bool {
        let kernel_count = net.modalities[idx].kernel_count();
        for (&(src, dst), cross) in &net.cross {
            if src == idx {
                for i in kernel_count..kernel_count + 200 {
                    if !cross.targets(i).is_empty() {
                        return false;
                    }
                }
            }
            if dst == idx {
                for j in kernel_count..kernel_count + 200 {
                    if !cross.sources(j).is_empty() {
                        return false;
                    }
                }
            }
        }
        true
    }

    #[test]
    fn compact_cross_edge_indices_remain_valid_after_extinction() {
        use sokm_kernel::KernelConfig;

        let kernel_cfg = KernelConfig {
            p1_kernel: Some(3),
            sigma_0: 0.5,
            theta_k: 0.05,
            ..KernelConfig::default()
        };
        let cross_cfg = CrossSokmConfig {
            require_class_match: false,
            xi: 0.0,
            min_weight: 0.0,
            p1: None,
            ..CrossSokmConfig::default()
        };
        let cfg = GestaltConfig {
            kernel: kernel_cfg.clone(),
            cross: cross_cfg.clone(),
            ..GestaltConfig::default()
        };

        let make_mod = || -> ConfiguredModality<HashEdgeStore<usize>> {
            ConfiguredModality::new(HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())
        };

        let mut net = ModalNetwork::new(cross_cfg);
        let a = net.add_modality(Box::new(make_mod()));
        let b = net.add_modality(Box::new(make_mod()));
        net.connect(a, b).unwrap();
        net.connect(b, a).unwrap();

        // Phase 1: co-train on [0.5] — grows kernels and cross-edges in both modalities.
        for t in 0u64..10 {
            let inputs = [
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
            ];
            net.tick(&[&[0.5f64], &[0.5f64]], &inputs);
        }

        assert!(
            net.cross_edge_count(a, b) > 0,
            "expected cross-edges after phase 1"
        );

        // Phase 2: drive modality 0 to [9.0] — old kernels go extinct after p1_kernel=3 ticks.
        for t in 10u64..26 {
            let inputs = [
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
            ];
            net.tick(&[&[9.0f64], &[0.5f64]], &inputs);
        }

        // Compact modality 0 — removes extinct kernels (original [0.5] region).
        net.compact(a);

        assert!(
            cross_edges_in_bounds(&net, a),
            "cross-edge indices out of bounds after compact(a)"
        );

        // compact(b) must be a no-op — modality 1 has no extinct kernels.
        let count_after_compact_a = net.cross_edge_count(a, b);
        net.compact(b);
        assert!(
            cross_edges_in_bounds(&net, b),
            "cross-edge indices referencing b out of bounds after compact(b) no-op"
        );
        assert_eq!(
            net.cross_edge_count(a, b),
            count_after_compact_a,
            "compact(b) must not drop edges when b has no extinct kernels"
        );

        // Functional: recall through surviving cross-edges must still work.
        let recall_result = net.recall(a, &[9.0f64], b);
        assert!(
            !recall_result.is_empty(),
            "expected recall to return results via surviving cross-edges"
        );

        assert!(
            net.cross_edge_count(a, b) > 0,
            "expected surviving cross-edges from new [9.0] region kernels"
        );

        // Tick must not panic — would panic if cross-edges pointed past kernel bounds.
        let inputs = [
            ModalInput {
                class: Some(1),
                event_time: 30,
            },
            ModalInput {
                class: Some(1),
                event_time: 30,
            },
        ];
        net.tick(&[&[9.0f64], &[0.5f64]], &inputs);
    }

    #[test]
    fn network_maintain_noop_when_not_configured() {
        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_modality()));
        let b = net.add_modality(Box::new(make_modality()));
        net.connect(a, b).unwrap();

        for t in 0..10u64 {
            let inputs = [
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
            ];
            net.tick(&[&[1.0f64], &[1.0f64]], &inputs);
        }
        let before = net.cross_edge_count(a, b);
        net.maintain(); // must not panic, must not drop edges
        assert_eq!(net.cross_edge_count(a, b), before);
    }

    #[test]
    fn network_maintain_reindexes_cross_edges() {
        use crate::config::GestaltConfig;
        use sokm_kernel::{KernelConfig, MergeSimilarConfig};

        let kernel_cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.1,
            merge_similar: Some(MergeSimilarConfig {
                threshold: 0.5,
                w_max: 10.0,
            }),
            ..KernelConfig::default()
        };
        let cfg = GestaltConfig {
            kernel: kernel_cfg.clone(),
            ..GestaltConfig::default()
        };

        let make_mod = || {
            ConfiguredModality::<HashEdgeStore<usize>>::new(
                HashEdgeStore::new(),
                cfg.sokm.clone(),
                cfg.kernel.clone(),
            )
        };

        let mut net = ModalNetwork::new(make_cross_cfg());
        let a = net.add_modality(Box::new(make_mod()));
        let b = net.add_modality(Box::new(make_mod()));
        net.connect(a, b).unwrap();
        net.connect(b, a).unwrap();

        for t in 0..10u64 {
            let inputs = [
                ModalInput {
                    class: Some(0),
                    event_time: t,
                },
                ModalInput {
                    class: Some(0),
                    event_time: t,
                },
            ];
            net.tick(&[&[0.0f64], &[0.0f64]], &inputs);
        }
        for t in 10..20u64 {
            let inputs = [
                ModalInput {
                    class: Some(0),
                    event_time: t,
                },
                ModalInput {
                    class: Some(0),
                    event_time: t,
                },
            ];
            net.tick(&[&[0.05f64], &[0.05f64]], &inputs);
        }

        net.maintain(); // compact + merge + reindex cross edges — must not panic

        let inputs = [
            ModalInput {
                class: Some(0),
                event_time: 30,
            },
            ModalInput {
                class: Some(0),
                event_time: 30,
            },
        ];
        net.tick(&[&[0.0f64], &[0.0f64]], &inputs);
    }
}
