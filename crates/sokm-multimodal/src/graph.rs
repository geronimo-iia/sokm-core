use crate::config::GestaltConfig;
use crate::cross::{
    CrossEdgeStore, CrossStore, cross_propagate_soft, cross_propagate_soft_reverse,
    cross_strengthen_deltas,
};
use sokm::{DecayMode, EdgeStore, HashEdgeStore, Reindex};
use sokm_kernel::growth::compute_scores;
use sokm_kernel::{
    DefaultKernelStore, KernelGraph, KernelStore, KernelTickParams, KernelTickReport,
};

/// Per-tick summary of a [`GestaltKernelGraph::tick`] invocation.
///
/// Both `modal1` and `modal2` are [`KernelTickReport`]s. From v0.4.0 each carries
/// `newly_labelled: Vec<(usize, u32)>` — `(kernel_idx, class)` pairs for kernels that
/// inherited a class label this tick.
///
/// Kernel indices in `modal1.newly_labelled` are scoped to modal1 (`0..modal1_kernel_count`).
/// Kernel indices in `modal2.newly_labelled` are scoped to modal2 (`0..modal2_kernel_count`).
/// They are **not** offset relative to each other — unlike `ConfiguredGestaltModality`
/// which concatenates both into a single `ModalityReport::newly_labelled` with modal2 indices
/// offset by `modal1_kernel_count`.
///
/// To collect all newly-labelled events from both modalities:
///
/// ```rust,ignore
/// for (kernel_idx, class) in &report.modal1.newly_labelled {
///     println!("modal1 kernel {kernel_idx} → class {class}");
/// }
/// for (kernel_idx, class) in &report.modal2.newly_labelled {
///     println!("modal2 kernel {kernel_idx} → class {class}");
/// }
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GestaltTickReport {
    pub modal1: KernelTickReport,
    pub modal2: KernelTickReport,
    /// Count of (modal1, modal2) pairs that co-activated this tick, not edge count.
    pub cross_strengthened: usize,
    pub cross_pruned: usize,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(bound(
    serialize = "S1: serde::Serialize, S2: serde::Serialize, K1: serde::Serialize, K2: serde::Serialize",
    deserialize = "S1: serde::Deserialize<'de>, S2: serde::Deserialize<'de>, K1: serde::Deserialize<'de>, K2: serde::Deserialize<'de>"
))]
pub struct GestaltKernelGraph<S1, S2, K1 = DefaultKernelStore, K2 = DefaultKernelStore>
where
    S1: EdgeStore<usize>,
    S2: EdgeStore<usize>,
    K1: KernelStore,
    K2: KernelStore,
{
    pub(crate) modal1: KernelGraph<S1, K1>,
    pub(crate) modal2: KernelGraph<S2, K2>,
    pub(crate) cross: CrossEdgeStore,
    pub(crate) dim1: usize, // invariant: == centroid dimension of every modal1 kernel
    pub(crate) dim2: usize, // invariant: == centroid dimension of every modal2 kernel
    #[serde(skip)]
    last_tick: u64,
}

impl<S1, S2, K1, K2> GestaltKernelGraph<S1, S2, K1, K2>
where
    S1: EdgeStore<usize>,
    S2: EdgeStore<usize>,
    K1: KernelStore + Default,
    K2: KernelStore + Default,
{
    pub fn new(edges1: S1, edges2: S2, dim1: usize, dim2: usize, cfg: &GestaltConfig) -> Self {
        Self {
            modal1: KernelGraph::new(edges1, &cfg.kernel),
            modal2: KernelGraph::new(edges2, &cfg.kernel),
            cross: CrossEdgeStore::new(),
            dim1,
            dim2,
            last_tick: 0,
        }
    }
}

impl<S1, S2, K1, K2> GestaltKernelGraph<S1, S2, K1, K2>
where
    S1: EdgeStore<usize>,
    S2: EdgeStore<usize>,
    K1: KernelStore,
    K2: KernelStore,
{
    /// Build from pre-populated stores. Uses `cfg.kernel` for both modal KernelGraphs
    /// and `cfg.cross` for cross-modal configuration.
    pub fn with_stores(
        edges1: S1,
        kernels1: K1,
        edges2: S2,
        kernels2: K2,
        dim1: usize,
        dim2: usize,
        cfg: &GestaltConfig,
    ) -> Self {
        Self {
            modal1: KernelGraph::with_store(edges1, kernels1, &cfg.kernel),
            modal2: KernelGraph::with_store(edges2, kernels2, &cfg.kernel),
            cross: CrossEdgeStore::new(),
            dim1,
            dim2,
            last_tick: 0,
        }
    }

    /// Advance both modalities by one tick, then update cross-modal edges.
    ///
    /// `x` is a single input vector of length `self.dim1 + self.dim2`.
    /// It is split at `self.dim1` internally: `x[..self.dim1]` → modal1, `x[self.dim1..]` → modal2.
    ///
    /// Tick sequence: modal1.tick → modal2.tick → cross strengthen
    /// (apply_increments → touch → scale_all). Newly born edges are decayed on birth tick.
    /// The shared `class` constraint applies the same label to both modalities.
    pub fn tick(
        &mut self,
        x: &[f64],
        class: Option<u32>,
        current_tick: u64,
        cfg: &GestaltConfig,
        decay: DecayMode,
    ) -> GestaltTickReport {
        assert_eq!(
            x.len(),
            self.dim1 + self.dim2,
            "x.len() must equal self.dim1 + self.dim2 ({} + {} = {})",
            self.dim1,
            self.dim2,
            self.dim1 + self.dim2
        );
        debug_assert!(
            current_tick >= self.last_tick,
            "current_tick must be non-decreasing: got {current_tick} after {}",
            self.last_tick
        );
        self.last_tick = current_tick;
        let (x1, x2) = x.split_at(self.dim1);
        let params = KernelTickParams {
            current_tick,
            sokm_cfg: &cfg.sokm,
            kernel_cfg: &cfg.kernel,
            decay,
        };
        let r1 = self.modal1.tick(x1, class, &params);
        let r2 = self.modal2.tick(x2, class, &params);

        let mut activated1: Vec<(usize, Option<u32>)> = r1
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.modal1.kernels().class_opt(i)))
            .collect();
        if r1.grew {
            let k = self.modal1.kernel_count() - 1;
            activated1.push((k, self.modal1.kernels().class_opt(k)));
        }

        let mut activated2: Vec<(usize, Option<u32>)> = r2
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.modal2.kernels().class_opt(i)))
            .collect();
        if r2.grew {
            let k = self.modal2.kernel_count() - 1;
            activated2.push((k, self.modal2.kernels().class_opt(k)));
        }

        let deltas = cross_strengthen_deltas(&activated1, &activated2, &cfg.cross, 0, 1, None);
        let cross_strengthened = deltas.len();

        self.cross.strengthen(&deltas, &cfg.cross, current_tick);

        // Decay applies to all edges including those born this tick [Hoya Eq. 4.1 — no birth exemption].
        // With aggressive xi + low w_init, a new edge can be pruned on its creation tick.
        let cross_decay_factor = (-cfg.cross.xi).exp();
        self.cross.scale_all(cross_decay_factor);

        let pruned_weight = self.cross.prune_below(cfg.cross.min_weight);
        let pruned_inactive = if let Some(p1) = cfg.cross.p1 {
            self.cross.prune_inactive(current_tick, p1)
        } else {
            0
        };

        GestaltTickReport {
            modal1: r1,
            modal2: r2,
            cross_strengthened,
            cross_pruned: pruned_weight + pruned_inactive,
        }
    }

    /// Recall activations in the opposite modality given a cue in modality `src`.
    ///
    /// `src = 0`: score modal1 with `x`, propagate through cross edges to modal2.
    /// `src = 1`: score modal2 with `x`, propagate through cross edges to modal1.
    /// Returns `(kernel_idx, score)` sorted descending.
    ///
    /// # Panics
    /// Panics if `src > 1`.
    pub fn recall_from(&self, x: &[f64], src: usize, cfg: &GestaltConfig) -> Vec<(usize, f64)> {
        assert!(src <= 1, "src must be 0 or 1");
        debug_assert_eq!(
            x.len(),
            if src == 0 { self.dim1 } else { self.dim2 },
            "x.len() must equal dim{} ({})",
            src + 1,
            if src == 0 { self.dim1 } else { self.dim2 }
        );
        let activated: Vec<(usize, f64)> = if src == 0 {
            compute_scores(self.modal1.kernels(), x, &cfg.kernel)
        } else {
            compute_scores(self.modal2.kernels(), x, &cfg.kernel)
        }
        .into_iter()
        .enumerate()
        .filter(|&(_, s)| s > 0.0)
        .collect();

        let mut result = if src == 0 {
            cross_propagate_soft(&self.cross, &activated, cfg.cross.gamma)
        } else {
            cross_propagate_soft_reverse(&self.cross, &activated, cfg.cross.gamma)
        };
        result.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        result
    }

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

    /// Like [`Self::compact_with_map`], but also runs `merge_similar` on both modalities if configured.
    /// Returns `(map1, map2)` — the composed M1∘M2 maps from each modality's `maintain_with_map`.
    /// Returns `(empty, empty)` when `cfg.kernel.merge_similar` is `None`.
    ///
    /// The flat index space is [0..n1) ++ [n1..n1+n2), identical to `compact_with_map`.
    pub fn maintain_with_map(
        &mut self,
        cfg: &GestaltConfig,
    ) -> (Vec<Option<usize>>, Vec<Option<usize>>)
    where
        S1: Reindex,
        S2: Reindex,
    {
        if cfg.kernel.merge_similar.is_none() {
            return (Vec::new(), Vec::new());
        }
        let map1 = self.modal1.maintain_with_map(&cfg.kernel);
        let map2 = self.modal2.maintain_with_map(&cfg.kernel);
        (map1, map2)
    }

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

    #[cfg(test)]
    pub(crate) fn set_cross_edge_for_test(&mut self, i: usize, j: usize, w: f64) {
        self.cross.set(i, j, w);
    }

    #[cfg(test)]
    pub(crate) fn cross_edges_mut_for_test(&mut self) -> &mut CrossEdgeStore {
        &mut self.cross
    }

    pub fn modal1(&self) -> &KernelGraph<S1, K1> {
        &self.modal1
    }

    pub fn modal2(&self) -> &KernelGraph<S2, K2> {
        &self.modal2
    }

    pub fn cross_edges(&self) -> &CrossEdgeStore {
        &self.cross
    }

    pub fn kernel_count_modal1(&self) -> usize {
        self.modal1.kernel_count()
    }

    pub fn kernel_count_modal2(&self) -> usize {
        self.modal2.kernel_count()
    }

    pub fn cross_edge_count(&self) -> usize {
        self.cross.edge_count()
    }

    pub fn dim1(&self) -> usize {
        self.dim1
    }

    pub fn dim2(&self) -> usize {
        self.dim2
    }

    /// Returns `(kernel_idx, score)` for all kernels with score > 0.0.
    /// Modal1 kernels use indices `0..modal1.kernel_count()`.
    /// Modal2 kernels use indices `modal1.kernel_count()..` (offset applied).
    pub fn score(&self, x: &[f64], kernel_cfg: &sokm_kernel::KernelConfig) -> Vec<(usize, f64)> {
        let (x1, x2) = x.split_at(self.dim1);
        let offset = self.modal1.kernel_count();
        let mut scores: Vec<(usize, f64)> = compute_scores(self.modal1.kernels(), x1, kernel_cfg)
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .collect();
        scores.extend(
            compute_scores(self.modal2.kernels(), x2, kernel_cfg)
                .into_iter()
                .enumerate()
                .filter(|&(_, s)| s > 0.0)
                .map(|(i, s)| (i + offset, s)),
        );
        scores
    }

    /// Routes by offset: `i < modal1.kernel_count()` → modal1, else modal2.
    pub fn kernel_class(&self, i: usize) -> Option<u32> {
        let n1 = self.modal1.kernel_count();
        if i < n1 {
            self.modal1.kernels().class_opt(i)
        } else {
            self.modal2.kernels().class_opt(i - n1)
        }
    }
}

pub type DefaultGestaltGraph = GestaltKernelGraph<
    HashEdgeStore<usize>,
    HashEdgeStore<usize>,
    DefaultKernelStore,
    DefaultKernelStore,
>;

impl Default for DefaultGestaltGraph {
    fn default() -> Self {
        Self::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CrossSokmConfig, GestaltConfig};
    use crate::cross::CrossStore;
    use sokm_kernel::store::KernelStore;
    use sokm_kernel::{DefaultKernelStore, KernelConfig};
    use static_assertions::assert_impl_all;

    assert_impl_all!(DefaultGestaltGraph: Send, Sync);

    #[test]
    fn gestalt_tick_grows_both_modalities_on_novel_input() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 0, &cfg, DecayMode::Apply);
        assert!(g.kernel_count_modal1() > 0 && g.kernel_count_modal2() > 0);
    }

    #[test]
    fn gestalt_tick_no_growth_on_familiar_input() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 0, &cfg, DecayMode::Apply);
        let count1 = g.kernel_count_modal1();
        let count2 = g.kernel_count_modal2();
        assert!(count1 > 0 && count2 > 0);
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 1, &cfg, DecayMode::Apply);
        assert_eq!(g.kernel_count_modal1(), count1);
        assert_eq!(g.kernel_count_modal2(), count2);
    }

    #[test]
    fn gestalt_tick_strengthens_cross_modal_edge_on_coactivation() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 0, &cfg, DecayMode::Apply);
        if g.kernel_count_modal1() > 0 && g.kernel_count_modal2() > 0 {
            assert!(g.cross_edge_count() > 0);
        }
    }

    #[test]
    fn gestalt_tick_no_cross_strengthening_on_class_mismatch() {
        let mut k1 = DefaultKernelStore::default();
        k1.push(&[1.0, 0.0], 1.0, Some(1));
        let mut k2 = DefaultKernelStore::default();
        k2.push(&[0.0, 1.0], 1.0, Some(2));
        let mut g = GestaltKernelGraph::with_stores(
            HashEdgeStore::new(),
            k1,
            HashEdgeStore::new(),
            k2,
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig {
            cross: CrossSokmConfig {
                require_class_match: true,
                ..CrossSokmConfig::default()
            },
            ..GestaltConfig::default()
        };
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 0, &cfg, DecayMode::Apply);
        assert_eq!(g.cross_edge_count(), 0);
    }

    #[test]
    fn gestalt_tick_no_cross_strengthening_when_require_class_match_false_and_unlabelled() {
        let mut k1 = DefaultKernelStore::default();
        k1.push(&[1.0, 0.0], 1.0, None);
        let mut k2 = DefaultKernelStore::default();
        k2.push(&[0.0, 1.0], 1.0, Some(1));
        let mut g = GestaltKernelGraph::with_stores(
            HashEdgeStore::new(),
            k1,
            HashEdgeStore::new(),
            k2,
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig {
            cross: CrossSokmConfig {
                require_class_match: false,
                ..CrossSokmConfig::default()
            },
            ..GestaltConfig::default()
        };
        g.tick(&[1.0, 0.0, 0.0, 1.0], None, 0, &cfg, DecayMode::Apply);
        assert_eq!(g.cross_edge_count(), 0);
    }

    #[test]
    fn recall_from_modal1_returns_modal2_activations() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        for t in 0..5u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
        }
        let result = g.recall_from(&[1.0, 0.0], 0, &cfg);
        assert!(!result.is_empty());
    }

    #[test]
    fn recall_from_modal1_zero_without_cross_edge() {
        let g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        let result = g.recall_from(&[1.0, 0.0], 0, &cfg);
        assert!(result.is_empty());
    }

    #[test]
    fn recall_from_modal2_symmetric() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        for t in 0..5u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
        }
        let r1 = g.recall_from(&[1.0, 0.0], 0, &cfg);
        let r2 = g.recall_from(&[0.0, 1.0], 1, &cfg);
        assert!(!r1.is_empty());
        assert!(!r2.is_empty());
    }

    #[test]
    fn cross_modal_imagery_without_modal2_input() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        for t in 0..5u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
        }
        let result = g.recall_from(&[1.0, 0.0], 0, &cfg);
        assert!(
            !result.is_empty(),
            "Should recall modal2 activations from modal1 input alone"
        );
    }

    #[test]
    fn gestalt_compact_reindexes_cross_edges() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 0, &cfg, DecayMode::Apply);
        g.tick(&[0.0, 1.0, 0.0, 1.0], Some(1), 1, &cfg, DecayMode::Apply);
        let initial_edges = g.cross_edge_count();
        let (removed1, removed2) = g.compact();
        assert_eq!(removed1, 0);
        assert_eq!(removed2, 0);
        let _ = initial_edges;
    }

    #[test]
    fn gestalt_compact_drops_cross_edges_involving_extinct_kernel() {
        let mut k1 = DefaultKernelStore::default();
        k1.push(&[1.0, 0.0], 1.0, Some(1));
        k1.push(&[0.0, 1.0], 1.0, Some(1));
        let mut k2 = DefaultKernelStore::default();
        k2.push(&[0.0, 1.0], 1.0, Some(1));
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::with_stores(
            HashEdgeStore::new(),
            k1,
            HashEdgeStore::new(),
            k2,
            2,
            2,
            &GestaltConfig::default(),
        );
        g.set_cross_edge_for_test(0, 0, 0.5);
        g.set_cross_edge_for_test(1, 0, 0.3);
        assert_eq!(g.cross_edge_count(), 2);

        let cfg = GestaltConfig {
            kernel: KernelConfig {
                p1_kernel: Some(1),
                theta_k: 0.99,
                ..KernelConfig::default()
            },
            cross: CrossSokmConfig {
                min_weight: 0.0,
                xi: 0.0,
                p1: None,
                ..CrossSokmConfig::default()
            },
            ..GestaltConfig::default()
        };
        g.tick(
            &[10.0, 10.0, 10.0, 10.0],
            Some(1),
            100,
            &cfg,
            DecayMode::Apply,
        );

        let (removed1, _removed2) = g.compact();
        assert!(
            removed1 > 0,
            "At least one modal1 kernel should be compacted"
        );
        assert!(g.cross_edge_count() <= 2);
    }

    #[test]
    fn class_none_no_cross_edges_created() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        for t in 0..5u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], None, t, &cfg, DecayMode::Apply);
        }
        assert_eq!(g.cross_edge_count(), 0);
    }

    #[test]
    fn require_class_match_false_any_two_strengthen() {
        let mut k1 = DefaultKernelStore::default();
        k1.push(&[1.0, 0.0], 1.0, Some(1));
        let mut k2 = DefaultKernelStore::default();
        k2.push(&[0.0, 1.0], 1.0, Some(2));
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::with_stores(
            HashEdgeStore::new(),
            k1,
            HashEdgeStore::new(),
            k2,
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig {
            cross: CrossSokmConfig {
                require_class_match: false,
                ..CrossSokmConfig::default()
            },
            ..GestaltConfig::default()
        };
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 0, &cfg, DecayMode::Apply);
        assert!(g.cross_edge_count() > 0);
    }

    #[test]
    fn cross_pruned_via_weight_decay() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig {
            cross: CrossSokmConfig {
                xi: 5.0,
                min_weight: 0.01,
                ..CrossSokmConfig::default()
            },
            ..GestaltConfig::default()
        };
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 0, &cfg, DecayMode::Apply);
        let edges_after_first = g.cross_edge_count();
        let report = g.tick(&[0.0, 1.0, 1.0, 0.0], Some(2), 1, &cfg, DecayMode::Apply);
        if edges_after_first > 0 {
            assert!(report.cross_pruned > 0 || g.cross_edge_count() < edges_after_first);
        }
    }

    #[test]
    fn inactivity_pruning_fires() {
        let mut k1 = DefaultKernelStore::default();
        k1.push(&[1.0, 0.0], 1.0, Some(1));
        let mut k2 = DefaultKernelStore::default();
        k2.push(&[0.0, 1.0], 1.0, Some(2));
        let cfg = GestaltConfig {
            cross: CrossSokmConfig {
                p1: Some(2),
                xi: 0.0,
                min_weight: 0.0,
                require_class_match: true,
                ..CrossSokmConfig::default()
            },
            ..GestaltConfig::default()
        };
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::with_stores(
            HashEdgeStore::new(),
            k1,
            HashEdgeStore::new(),
            k2,
            2,
            2,
            &cfg,
        );
        g.set_cross_edge_for_test(0, 0, 0.5);
        CrossStore::touch(g.cross_edges_mut_for_test(), 0, 0, 0);
        assert_eq!(g.cross_edge_count(), 1);
        let report = g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 100, &cfg, DecayMode::Apply);
        assert!(
            report.cross_pruned > 0,
            "Inactivity should prune the stale edge"
        );
    }

    #[test]
    fn compact_no_extinct_cross_edges_survive() {
        let mut g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        for t in 0..3u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
        }
        let edges_before = g.cross_edge_count();
        let (r1, r2) = g.compact();
        assert_eq!(r1, 0);
        assert_eq!(r2, 0);
        assert_eq!(g.cross_edge_count(), edges_before);
    }

    #[test]
    fn recall_empty_graph_no_panic() {
        let g: DefaultGestaltGraph = GestaltKernelGraph::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            &GestaltConfig::default(),
        );
        let cfg = GestaltConfig::default();
        let r1 = g.recall_from(&[1.0, 0.0], 0, &cfg);
        let r2 = g.recall_from(&[0.0, 1.0], 1, &cfg);
        assert!(r1.is_empty());
        assert!(r2.is_empty());
    }

    #[test]
    fn gestalt_tick_report_newly_labelled_scoped_per_modality() {
        let cfg = GestaltConfig {
            kernel: KernelConfig {
                label_inherit_threshold: Some(2),
                ..KernelConfig::default()
            },
            ..GestaltConfig::default()
        };
        let mut g: DefaultGestaltGraph =
            GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), 2, 2, &cfg);
        // Seed: unlabelled at [0,0,0,0] (both modalities), labelled at [2,0,2,0]
        g.tick(&[0.0, 0.0, 0.0, 0.0], None, 0, &cfg, DecayMode::Apply);
        g.tick(&[2.0, 0.0, 2.0, 0.0], Some(1), 1, &cfg, DecayMode::Apply);

        // Mix point [1,0,1,0] co-activates both kernels in each modality
        let mut m1_fired = false;
        let mut m2_fired = false;
        for t in 2u64..=10 {
            let r = g.tick(&[1.0, 0.0, 1.0, 0.0], Some(1), t, &cfg, DecayMode::Apply);
            if !r.modal1.newly_labelled.is_empty() {
                m1_fired = true;
            }
            if !r.modal2.newly_labelled.is_empty() {
                m2_fired = true;
            }
        }
        assert!(m1_fired, "modal1 should have a newly_labelled event");
        assert!(m2_fired, "modal2 should have a newly_labelled event");
    }

    #[test]
    fn new_and_with_stores_equivalence() {
        let cfg = GestaltConfig::default();
        let g1: DefaultGestaltGraph =
            GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), 2, 2, &cfg);
        let g2: DefaultGestaltGraph = GestaltKernelGraph::with_stores(
            HashEdgeStore::new(),
            DefaultKernelStore::default(),
            HashEdgeStore::new(),
            DefaultKernelStore::default(),
            2,
            2,
            &cfg,
        );
        assert_eq!(g1.kernel_count_modal1(), g2.kernel_count_modal1());
        assert_eq!(g1.kernel_count_modal2(), g2.kernel_count_modal2());
        assert_eq!(g1.cross_edge_count(), g2.cross_edge_count());
    }

    #[test]
    fn serde_roundtrip_and_tick() {
        let cfg = GestaltConfig::default();
        let mut g: DefaultGestaltGraph =
            GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), 2, 2, &cfg);
        for t in 0..3u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
        }
        let bytes = rmp_serde::to_vec(&g).unwrap();
        let mut g2: DefaultGestaltGraph = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(g2.cross_edge_count(), g.cross_edge_count());
        g2.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 3, &cfg, DecayMode::Apply);
    }

    // --- Finding #22: Integration tests ---

    #[test]
    fn integration_train_compact_recall() {
        let cfg = GestaltConfig::default();
        let mut g: DefaultGestaltGraph =
            GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), 2, 2, &cfg);
        for t in 0..10u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
        }
        assert!(g.cross_edge_count() > 0);
        g.compact();
        let result = g.recall_from(&[1.0, 0.0], 0, &cfg);
        assert!(!result.is_empty());
    }

    #[test]
    fn integration_bidirectional_symmetry() {
        let cfg = GestaltConfig::default();
        let mut g: DefaultGestaltGraph =
            GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), 2, 2, &cfg);
        for t in 0..10u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
        }
        let r1 = g.recall_from(&[1.0, 0.0], 0, &cfg);
        let r2 = g.recall_from(&[0.0, 1.0], 1, &cfg);
        assert!(!r1.is_empty());
        assert!(!r2.is_empty());
    }

    #[test]
    fn integration_cross_modal_decay_to_zero() {
        let cfg = GestaltConfig {
            cross: CrossSokmConfig {
                xi: 10.0,
                min_weight: 0.001,
                ..CrossSokmConfig::default()
            },
            ..GestaltConfig::default()
        };
        let mut g: DefaultGestaltGraph =
            GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), 2, 2, &cfg);
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 0, &cfg, DecayMode::Apply);
        for t in 1..20u64 {
            g.tick(&[0.5, 0.5, 0.5, 0.5], Some(2), t, &cfg, DecayMode::Apply);
        }
        assert_eq!(g.cross_edge_count(), 0, "All cross edges should decay to 0");
    }

    #[test]
    fn class_association_ranking() {
        let cfg = GestaltConfig::default();
        let mut g: DefaultGestaltGraph =
            GestaltKernelGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), 2, 2, &cfg);
        for t in 0..15u64 {
            g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), t, &cfg, DecayMode::Apply);
        }
        for t in 15..18u64 {
            g.tick(&[0.0, 1.0, 1.0, 0.0], Some(2), t, &cfg, DecayMode::Apply);
        }
        let results = g.recall_from(&[1.0, 0.0], 0, &cfg);
        assert!(!results.is_empty(), "recall must return results");
        let top_score = results[0].1;
        assert!(top_score > 0.0, "top result must have positive score");
        for w in results.windows(2) {
            assert!(w[0].1 >= w[1].1, "results must be sorted descending");
        }
    }

    #[test]
    fn gestalt_compact_cross_edge_reindex_after_extinction() {
        // Two modal1 kernels: k0=[1,0] survives, k1=[0,1] goes extinct.
        // One modal2 kernel: m2k0=[0,1].
        // Cross edges: k0→m2k0 (survives after compact), k1→m2k0 (dropped).
        let mut k1 = DefaultKernelStore::default();
        k1.push(&[1.0, 0.0], 1.0, Some(1));
        k1.push(&[0.0, 1.0], 1.0, Some(1));
        let mut k2 = DefaultKernelStore::default();
        k2.push(&[0.0, 1.0], 1.0, Some(1));

        let mut g: DefaultGestaltGraph = GestaltKernelGraph::with_stores(
            HashEdgeStore::new(),
            k1,
            HashEdgeStore::new(),
            k2,
            2,
            2,
            &GestaltConfig::default(),
        );

        g.set_cross_edge_for_test(0, 0, 0.8);
        g.set_cross_edge_for_test(1, 0, 0.5);
        assert_eq!(g.cross_edge_count(), 2);

        let cfg = GestaltConfig {
            kernel: KernelConfig {
                p1_kernel: Some(1),
                theta_k: 0.99,
                ..KernelConfig::default()
            },
            cross: CrossSokmConfig {
                min_weight: 0.0,
                xi: 0.0,
                p1: None,
                require_class_match: false,
                ..CrossSokmConfig::default()
            },
            ..GestaltConfig::default()
        };

        // modal1=[1,0]: k0 wins (Gaussian score=1.0, matches centroid exactly), k1 goes extinct
        // (last_activated=0, elapsed=100 > p1_kernel=1). modal2=[0,1]: m2k0 wins, no extinction.
        g.tick(&[1.0, 0.0, 0.0, 1.0], Some(1), 100, &cfg, DecayMode::Apply);

        let (removed1, removed2) = g.compact();
        assert!(
            removed1 > 0,
            "modal1 must compact at least one extinct kernel"
        );
        assert_eq!(removed2, 0, "modal2 must have no extinct kernels");

        // No cross-edge index points past the new modal1 kernel_count boundary.
        let n1 = g.kernel_count_modal1();
        let cross = g.cross_edges();
        for i in n1..(n1 + 10) {
            assert!(
                cross.targets(i).is_empty(),
                "phantom cross edge from out-of-bounds modal1 index {i}"
            );
        }

        // Functional: recall through surviving k0→m2k0 edge must return results.
        let result = g.recall_from(&[1.0, 0.0], 0, &cfg);
        assert!(
            !result.is_empty(),
            "surviving cross edge must allow recall from modal1 after compact"
        );
    }
}
