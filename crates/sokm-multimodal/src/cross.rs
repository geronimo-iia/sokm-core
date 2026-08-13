use crate::config::CrossSokmConfig;
use sokm::ClassAlignment;

pub trait CrossStore {
    /// Weight of directed edge modal1\[i\] → modal2\[j\]. 0.0 if absent.
    fn get(&self, i: usize, j: usize) -> f64;
    /// Set edge weight. `w <= 0.0` removes the edge (both weight and tick entries).
    fn set(&mut self, i: usize, j: usize, w: f64);
    /// All modal2 targets reachable from modal1\[i\], with weights. O(degree).
    ///
    /// Note: `CrossStore` is not object-safe due to RPITIT return types.
    /// No code currently uses `dyn CrossStore`; if that changes, introduce a
    /// separate `DynCrossStore` trait with `Vec` returns.
    fn targets(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_;
    /// All modal1 sources that reach modal2\[j\], with weights. O(degree).
    fn sources(&self, j: usize) -> impl Iterator<Item = (usize, f64)> + '_;
    /// Mark edge (i, j) as active at `tick`. `0` is the sentinel meaning "never touched".
    /// Calling `touch` on an edge that has no weight entry is a no-op (does not create the edge).
    fn touch(&mut self, i: usize, j: usize, tick: u64);
    /// Last tick the edge was touched. Returns `0` (sentinel) if never touched or absent.
    /// `prune_inactive` treats `0` as "last_active at tick 0" — with `p1 = u64::MAX` this
    /// means the edge is never pruned by inactivity.
    fn last_active(&self, i: usize, j: usize) -> u64;
    fn edge_count(&self) -> usize;
    /// Multiply all weights by `factor`. Used for decay: `factor = exp(-xi)`.
    /// Pure multiply — no entries removed. All pruning via `prune_below`.
    fn scale_all(&mut self, factor: f64);
    /// Add delta increments to edge weights, clamped to [0, w_max].
    /// First co-activation creates edge at `w_init`; `delta` is NOT applied on first
    /// encounter — applied from second co-activation onward.
    fn apply_increments(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig);
    /// Apply increments and record the active tick atomically.
    /// Equivalent to calling `apply_increments` then `touch` for each delta.
    /// Prefer this over calling them separately.
    fn strengthen(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig, tick: u64) {
        self.apply_increments(deltas, cfg);
        for &(i, j, _) in deltas {
            self.touch(i, j, tick);
        }
    }
    /// Remove edges with weight < threshold. Returns count removed.
    /// Exact boundary (weight == threshold) is NOT pruned.
    fn prune_below(&mut self, threshold: f64) -> usize;
    /// Remove edges not touched in the last `p1` ticks. Returns count removed.
    /// Boundary: `current_tick - last_active == p1` is NOT pruned (uses strict `>`).
    fn prune_inactive(&mut self, current_tick: u64, p1: u64) -> usize;
    /// Reindex after compact on either modality.
    fn reindex(&mut self, map1: &[Option<usize>], map2: &[Option<usize>]);
}

/// Directed bipartite edge store (modal1 → modal2), HashMap-backed.
/// O(1) get/set, O(degree) targets via forward index, O(1) sources lookup via reverse index.
pub struct CrossEdgeStore {
    edges: std::collections::HashMap<(usize, usize), (f64, u64)>,
    forward: std::collections::HashMap<usize, Vec<usize>>,
    reverse: std::collections::HashMap<usize, Vec<usize>>,
}

/// Wire format for serialization. Edges stored as a flat list to avoid
/// JSON's string-key constraint on `HashMap<(usize,usize), _>`.
#[derive(serde::Serialize, serde::Deserialize)]
struct CrossEdgeStoreWire {
    /// Each entry: `[i, j, w, t]`
    edges: Vec<(usize, usize, f64, u64)>,
}

impl serde::Serialize for CrossEdgeStore {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // `forward` and `reverse` are derived indices — excluded from the wire format.
        let wire = CrossEdgeStoreWire {
            edges: self
                .edges
                .iter()
                .map(|(&(i, j), &(w, t))| (i, j, w, t))
                .collect(),
        };
        wire.serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for CrossEdgeStore {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = CrossEdgeStoreWire::deserialize(deserializer)?;
        let mut edges = std::collections::HashMap::new();
        let mut forward: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        let mut reverse: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        for (i, j, w, t) in wire.edges {
            edges.insert((i, j), (w, t));
            forward.entry(i).or_default().push(j);
            reverse.entry(j).or_default().push(i);
        }
        Ok(Self {
            edges,
            forward,
            reverse,
        })
    }
}

impl CrossEdgeStore {
    pub fn new() -> Self {
        Self {
            edges: std::collections::HashMap::new(),
            forward: std::collections::HashMap::new(),
            reverse: std::collections::HashMap::new(),
        }
    }

    pub fn edge_count(&self) -> usize {
        <Self as CrossStore>::edge_count(self)
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        <Self as CrossStore>::get(self, i, j)
    }

    pub fn targets(&self, i: usize) -> Vec<(usize, f64)> {
        <Self as CrossStore>::targets(self, i).collect()
    }

    pub fn sources(&self, j: usize) -> Vec<(usize, f64)> {
        <Self as CrossStore>::sources(self, j).collect()
    }

    /// Iterate all stored edges as `(src_idx, dst_idx, weight)`. Order unspecified.
    pub fn iter_edges(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.edges.iter().map(|(&(i, j), &(w, _))| (i, j, w))
    }
}

impl Default for CrossEdgeStore {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossStore for CrossEdgeStore {
    fn get(&self, i: usize, j: usize) -> f64 {
        self.edges.get(&(i, j)).map_or(0.0, |e| e.0)
    }

    fn set(&mut self, i: usize, j: usize, w: f64) {
        if w <= 0.0 {
            if self.edges.remove(&(i, j)).is_some() {
                if let Some(targets) = self.forward.get_mut(&i) {
                    targets.retain(|&t| t != j);
                    if targets.is_empty() {
                        self.forward.remove(&i);
                    }
                }
                if let Some(sources) = self.reverse.get_mut(&j) {
                    sources.retain(|&s| s != i);
                    if sources.is_empty() {
                        self.reverse.remove(&j);
                    }
                }
            }
        } else {
            // entry API: single lookup. Preserve existing tick on weight update.
            let entry = self.edges.entry((i, j));
            let is_new = matches!(entry, std::collections::hash_map::Entry::Vacant(_));
            entry.and_modify(|e| e.0 = w).or_insert((w, 0));
            if is_new {
                self.forward.entry(i).or_default().push(j);
                self.reverse.entry(j).or_default().push(i);
            }
        }
    }

    fn targets(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.forward
            .get(&i)
            .into_iter()
            .flat_map(move |js| js.iter().map(move |&j| (j, self.edges[&(i, j)].0)))
    }

    fn sources(&self, j: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.reverse
            .get(&j)
            .into_iter()
            .flat_map(move |srcs| srcs.iter().map(move |&i| (i, self.edges[&(i, j)].0)))
    }

    fn touch(&mut self, i: usize, j: usize, tick: u64) {
        if let Some(e) = self.edges.get_mut(&(i, j)) {
            e.1 = tick;
        }
    }

    fn last_active(&self, i: usize, j: usize) -> u64 {
        self.edges.get(&(i, j)).map_or(0, |e| e.1)
    }

    fn edge_count(&self) -> usize {
        self.edges.len()
    }

    fn scale_all(&mut self, factor: f64) {
        for e in self.edges.values_mut() {
            e.0 *= factor;
        }
    }

    fn apply_increments(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig) {
        for &(i, j, _delta) in deltas {
            if let Some(e) = self.edges.get_mut(&(i, j)) {
                e.0 = (e.0 + _delta).min(cfg.w_max);
            } else {
                self.edges.insert((i, j), (cfg.w_init, 0));
                self.forward.entry(i).or_default().push(j);
                self.reverse.entry(j).or_default().push(i);
            }
        }
    }

    fn strengthen(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig, tick: u64) {
        for &(i, j, delta) in deltas {
            if let Some(e) = self.edges.get_mut(&(i, j)) {
                e.0 = (e.0 + delta).min(cfg.w_max);
                e.1 = tick;
            } else {
                self.edges.insert((i, j), (cfg.w_init, tick));
                self.forward.entry(i).or_default().push(j);
                self.reverse.entry(j).or_default().push(i);
            }
        }
    }

    fn prune_below(&mut self, threshold: f64) -> usize {
        let to_remove: Vec<(usize, usize)> = self
            .edges
            .iter()
            .filter(|(_, e)| e.0 < threshold)
            .map(|(&k, _)| k)
            .collect();
        for &(i, j) in &to_remove {
            self.edges.remove(&(i, j));
            if let Some(targets) = self.forward.get_mut(&i) {
                targets.retain(|&t| t != j);
                if targets.is_empty() {
                    self.forward.remove(&i);
                }
            }
            if let Some(sources) = self.reverse.get_mut(&j) {
                sources.retain(|&s| s != i);
                if sources.is_empty() {
                    self.reverse.remove(&j);
                }
            }
        }
        to_remove.len()
    }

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
            if let Some(targets) = self.forward.get_mut(&i) {
                targets.retain(|&t| t != j);
                if targets.is_empty() {
                    self.forward.remove(&i);
                }
            }
            if let Some(sources) = self.reverse.get_mut(&j) {
                sources.retain(|&s| s != i);
                if sources.is_empty() {
                    self.reverse.remove(&j);
                }
            }
        }
        count
    }

    fn reindex(&mut self, map1: &[Option<usize>], map2: &[Option<usize>]) {
        let old_edges: Vec<_> = self.edges.drain().collect();
        self.forward.clear();
        self.reverse.clear();
        for ((old_i, old_j), (w, t)) in old_edges {
            let new_i = map1.get(old_i).and_then(|x| *x);
            let new_j = map2.get(old_j).and_then(|x| *x);
            if let (Some(ni), Some(nj)) = (new_i, new_j) {
                self.edges.insert((ni, nj), (w, t));
                self.forward.entry(ni).or_default().push(nj);
                self.reverse.entry(nj).or_default().push(ni);
            }
        }
    }
}

/// Propagate soft activation from modal1 into modal2 space via cross-modal edges.
/// All modal1 kernels with score > 0 contribute: modal2\[j\] += γ · w_ij · score_i.
/// \[Hoya Eq. 4.3 applied cross-modally\] \[INFERRED\]
pub fn cross_propagate_soft(
    cross: &impl CrossStore,
    modal1_scores: &[(usize, f64)],
    gamma: f64,
) -> Vec<(usize, f64)> {
    let mut acc: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    for &(i, score) in modal1_scores {
        for (j, w) in cross.targets(i) {
            *acc.entry(j).or_insert(0.0) += gamma * w * score;
        }
    }
    acc.into_iter().collect()
}

/// Reverse propagation: modal2 activations → modal1 space via cross-modal edges.
/// modal1\[i\] += γ · w_ij · score_j for all (i, j) where j is active in modal2.
/// Symmetric counterpart to [`cross_propagate_soft`].
pub fn cross_propagate_soft_reverse(
    cross: &impl CrossStore,
    modal2_scores: &[(usize, f64)],
    gamma: f64,
) -> Vec<(usize, f64)> {
    let mut acc: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    for &(j, score) in modal2_scores {
        for (i, w) in cross.sources(j) {
            *acc.entry(i).or_insert(0.0) += gamma * w * score;
        }
    }
    acc.into_iter().collect()
}

/// Compute cross-modal Hebbian strengthening deltas.
///
/// Filter logic:
/// - `require_class_match=false`: fires for any two labelled kernels (Some(_), Some(_))
/// - `require_class_match=true`: fires when `a == b` (raw equality, fast path)
///   OR when `alignment.aligned(src, a, dst, b)` (declared cross-modal equivalence)
/// - `None` kernels never participate regardless of flag
/// - `alignment=None` with `require_class_match=true`: raw equality only (existing behaviour)
pub fn cross_strengthen_deltas(
    modal1_activated: &[(usize, Option<u32>)],
    modal2_activated: &[(usize, Option<u32>)],
    cfg: &CrossSokmConfig,
    src: usize,
    dst: usize,
    alignment: Option<&ClassAlignment>,
) -> Vec<(usize, usize, f64)> {
    let mut deltas = Vec::new();
    for &(i, class1) in modal1_activated {
        for &(j, class2) in modal2_activated {
            let fires = if cfg.require_class_match {
                match (class1, class2) {
                    (Some(a), Some(b)) => {
                        a == b
                            || alignment
                                .map(|al| al.aligned(src, a, dst, b))
                                .unwrap_or(false)
                    }
                    _ => false,
                }
            } else {
                matches!((class1, class2), (Some(_), Some(_)))
            };
            if fires {
                deltas.push((i, j, cfg.delta));
            }
        }
    }
    deltas
}

#[cfg(test)]
mod tests {
    use super::*;
    use static_assertions::assert_impl_all;

    assert_impl_all!(CrossEdgeStore: Send, Sync);

    fn cfg() -> CrossSokmConfig {
        CrossSokmConfig::default()
    }

    // --- CrossSokmConfig::validate tests (finding #18) ---

    #[test]
    fn validate_gamma_zero_invalid() {
        let c = CrossSokmConfig {
            gamma: 0.0,
            ..cfg()
        };
        assert!(c.validate().is_err());
    }

    #[test]
    fn validate_gamma_positive_valid() {
        let c = CrossSokmConfig {
            gamma: 1.0,
            ..cfg()
        };
        assert!(c.validate().is_ok());
    }

    #[test]
    fn validate_xi_zero_valid() {
        let c = CrossSokmConfig { xi: 0.0, ..cfg() };
        assert!(c.validate().is_ok());
    }

    #[test]
    fn validate_xi_negative_invalid() {
        let c = CrossSokmConfig { xi: -0.01, ..cfg() };
        assert!(c.validate().is_err());
    }

    #[test]
    fn validate_w_init_exceeds_w_max_invalid() {
        let c = CrossSokmConfig {
            w_init: 2.0,
            w_max: 1.0,
            ..cfg()
        };
        assert!(c.validate().is_err());
    }

    #[test]
    fn validate_w_init_equals_w_max_valid() {
        let c = CrossSokmConfig {
            w_init: 1.0,
            w_max: 1.0,
            ..cfg()
        };
        assert!(c.validate().is_ok());
    }

    #[test]
    fn validate_delta_zero_valid() {
        let c = CrossSokmConfig {
            delta: 0.0,
            ..cfg()
        };
        assert!(c.validate().is_ok());
    }

    // --- CrossEdgeStore tests (finding #19) ---

    #[test]
    fn set_zero_removes_edge() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 1.0);
        CrossStore::touch(&mut s, 0, 1, 5);
        s.set(0, 1, 0.0);
        assert_eq!(s.edge_count(), 0);
        assert_eq!(CrossStore::last_active(&s, 0, 1), 0);
    }

    #[test]
    fn set_negative_removes_edge() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 1.0);
        s.set(0, 1, -1.0);
        assert_eq!(s.edge_count(), 0);
    }

    #[test]
    fn set_nonexistent_zero_noop() {
        let mut s = CrossEdgeStore::new();
        s.set(5, 5, 0.0);
        assert_eq!(s.edge_count(), 0);
    }

    #[test]
    fn apply_increments_existing_edge_increments() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 0.5);
        let c = cfg();
        CrossStore::apply_increments(&mut s, &[(0, 0, 0.1)], &c);
        assert!((CrossStore::get(&s, 0, 0) - 0.6).abs() < 1e-9);
    }

    #[test]
    fn apply_increments_new_edge_at_w_init() {
        let mut s = CrossEdgeStore::new();
        let c = cfg();
        CrossStore::apply_increments(&mut s, &[(0, 0, c.delta)], &c);
        assert!((CrossStore::get(&s, 0, 0) - c.w_init).abs() < 1e-9);
    }

    #[test]
    fn apply_increments_second_call_applies_delta() {
        // First call: edge created at w_init (delta ignored)
        // Second call: delta is applied
        let mut s = CrossEdgeStore::new();
        let c = cfg();
        CrossStore::apply_increments(&mut s, &[(0, 0, c.delta)], &c);
        let after_first = CrossStore::get(&s, 0, 0);
        assert!((after_first - c.w_init).abs() < 1e-9);
        CrossStore::apply_increments(&mut s, &[(0, 0, c.delta)], &c);
        let after_second = CrossStore::get(&s, 0, 0);
        assert!((after_second - (c.w_init + c.delta).min(c.w_max)).abs() < 1e-9);
    }

    #[test]
    fn apply_increments_clamps_to_w_max() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 0.95);
        let c = cfg();
        CrossStore::apply_increments(&mut s, &[(0, 0, 0.1)], &c);
        assert!((CrossStore::get(&s, 0, 0) - c.w_max).abs() < 1e-9);
    }

    #[test]
    fn scale_all_zero_preserves_edge_count() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 1.0);
        s.set(1, 0, 0.5);
        CrossStore::scale_all(&mut s, 0.0);
        assert_eq!(s.edge_count(), 2);
    }

    #[test]
    fn prune_below_exact_boundary_not_pruned() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 0.5);
        let removed = CrossStore::prune_below(&mut s, 0.5);
        assert_eq!(removed, 0);
        assert_eq!(s.edge_count(), 1);
    }

    #[test]
    fn prune_inactive_max_p1_never_prunes() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 1.0);
        // Never touched → last_active = 0, but p1 = u64::MAX means no prune
        let removed = CrossStore::prune_inactive(&mut s, 1000, u64::MAX);
        assert_eq!(removed, 0);
    }

    #[test]
    fn prune_inactive_untouched_edge_pruned() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 1.0);
        // last_active=0, current_tick=10, p1=5 → 10 - 0 = 10 > 5 → pruned
        let removed = CrossStore::prune_inactive(&mut s, 10, 5);
        assert_eq!(removed, 1);
        assert_eq!(s.edge_count(), 0);
    }

    #[test]
    fn prune_inactive_boundary_not_pruned() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 1.0);
        CrossStore::touch(&mut s, 0, 0, 5);
        // current_tick=10, last_active=5, p1=5 → 10-5=5 == p1 → NOT pruned (strict >)
        let removed = CrossStore::prune_inactive(&mut s, 10, 5);
        assert_eq!(removed, 0);
    }

    #[test]
    fn touch_without_prior_set_no_panic() {
        let mut s = CrossEdgeStore::new();
        // No edge exists — touch should not create one and should not panic
        CrossStore::touch(&mut s, 99, 99, 1);
        assert_eq!(s.edge_count(), 0);
    }

    #[test]
    fn reindex_preserves_tick_values() {
        let mut s = CrossEdgeStore::new();
        s.set(1, 1, 0.7);
        CrossStore::touch(&mut s, 1, 1, 42);
        s.reindex(&[None, Some(0)], &[None, Some(0)]);
        assert_eq!(s.edge_count(), 1);
        assert!((CrossStore::get(&s, 0, 0) - 0.7).abs() < 1e-9);
        assert_eq!(CrossStore::last_active(&s, 0, 0), 42);
    }

    #[test]
    fn reindex_empty_maps_no_panic() {
        let mut s = CrossEdgeStore::new();
        s.reindex(&[], &[]);
        assert_eq!(s.edge_count(), 0);
    }

    #[test]
    fn reindex_both_modalities_compact() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 1.0);
        s.set(1, 1, 0.5);
        // Remove index 0 from both → only (1,1) survives as (0,0)
        s.reindex(&[None, Some(0)], &[None, Some(0)]);
        assert_eq!(s.edge_count(), 1);
        assert!((CrossStore::get(&s, 0, 0) - 0.5).abs() < 1e-9);
    }

    // --- CrossStore::strengthen tests ---

    #[test]
    fn strengthen_sets_weight_and_tick() {
        let mut store = CrossEdgeStore::new();
        let cfg = CrossSokmConfig::default();
        let deltas = vec![(0usize, 1usize, 0.1f64)];

        // First call creates edge at w_init
        store.strengthen(&deltas, &cfg, 5);
        assert!(store.get(0, 1) > 0.0);
        assert_eq!(CrossStore::last_active(&store, 0, 1), 5);
    }

    #[test]
    fn strengthen_touch_tick_updated_on_second_call() {
        let mut store = CrossEdgeStore::new();
        let cfg = CrossSokmConfig::default();
        let deltas = vec![(0usize, 1usize, 0.1f64)];

        store.strengthen(&deltas, &cfg, 5);
        store.strengthen(&deltas, &cfg, 10);
        assert_eq!(CrossStore::last_active(&store, 0, 1), 10);
    }

    #[test]
    fn strengthen_no_touch_for_empty_deltas() {
        let mut store = CrossEdgeStore::new();
        let cfg = CrossSokmConfig::default();
        store.strengthen(&[], &cfg, 99);
        assert_eq!(store.edge_count(), 0);
    }

    #[test]
    fn strengthen_new_edge_tick_set_not_zero() {
        // New edge: weight = w_init (delta NOT applied), tick = provided tick (not 0)
        let mut store = CrossEdgeStore::new();
        let cfg = CrossSokmConfig::default();
        store.strengthen(&[(0usize, 1usize, cfg.delta)], &cfg, 7);
        assert!(
            (CrossStore::get(&store, 0, 1) - cfg.w_init).abs() < 1e-9,
            "new edge weight must be w_init, delta is ignored on first encounter"
        );
        assert_eq!(
            CrossStore::last_active(&store, 0, 1),
            7,
            "new edge tick must be set immediately, not left at 0"
        );
    }

    #[test]
    fn strengthen_existing_edge_weight_and_tick_both_updated() {
        // Existing edge: weight incremented + clamped, tick updated — in one logical operation
        let mut store = CrossEdgeStore::new();
        let cfg = CrossSokmConfig::default();
        // Prime the edge (first call creates at w_init, tick=5)
        store.strengthen(&[(0usize, 1usize, cfg.delta)], &cfg, 5);
        let w_after_first = CrossStore::get(&store, 0, 1);
        // Second call: increments weight, updates tick
        store.strengthen(&[(0usize, 1usize, cfg.delta)], &cfg, 10);
        let expected_w = (w_after_first + cfg.delta).min(cfg.w_max);
        assert!(
            (CrossStore::get(&store, 0, 1) - expected_w).abs() < 1e-9,
            "existing edge: weight must be incremented by delta and clamped to w_max"
        );
        assert_eq!(
            CrossStore::last_active(&store, 0, 1),
            10,
            "existing edge: tick must be updated to the new tick"
        );
    }

    // --- Free function tests (finding #20) ---

    #[test]
    fn cross_propagate_soft_empty_scores_empty_result() {
        let s = CrossEdgeStore::new();
        let result = cross_propagate_soft(&s, &[], 1.0);
        assert!(result.is_empty());
    }

    #[test]
    fn cross_propagate_soft_zero_score_entry() {
        // If a score is 0.0, multiplication yields 0.0 but we still check behavior
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 1.0);
        let result = cross_propagate_soft(&s, &[(0, 0.0)], 1.0);
        // 0.0 * w * gamma = 0.0 — included in result as 0.0
        if !result.is_empty() {
            assert!(result.iter().all(|&(_, v)| v.abs() < 1e-15));
        }
    }

    #[test]
    fn cross_propagate_soft_reverse_symmetry() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 0.8);
        // Forward: modal1[0] → modal2[1]
        let fwd = cross_propagate_soft(&s, &[(0, 1.0)], 1.0);
        // Reverse: modal2[1] → modal1[0]
        let rev = cross_propagate_soft_reverse(&s, &[(1, 1.0)], 1.0);
        assert_eq!(fwd.len(), 1);
        assert_eq!(rev.len(), 1);
        assert!((fwd[0].1 - rev[0].1).abs() < 1e-9);
    }

    #[test]
    fn cross_propagate_soft_reverse_empty_scores() {
        let s = CrossEdgeStore::new();
        let result = cross_propagate_soft_reverse(&s, &[], 1.0);
        assert!(result.is_empty());
    }

    #[test]
    fn cross_strengthen_deltas_empty_modal1_fired() {
        let c = cfg();
        let deltas = cross_strengthen_deltas(&[], &[(0, Some(1))], &c, 0, 1, None);
        assert!(deltas.is_empty());
    }

    #[test]
    fn cross_strengthen_deltas_empty_activations() {
        let c = cfg();
        let deltas = cross_strengthen_deltas(&[(0, Some(1))], &[], &c, 0, 1, None);
        assert!(deltas.is_empty());
    }

    #[test]
    fn cross_strengthen_deltas_no_class_match_allows_any() {
        let mut c = cfg();
        c.require_class_match = false;
        let deltas = cross_strengthen_deltas(&[(0, Some(1))], &[(0, Some(99))], &c, 0, 1, None);
        assert_eq!(deltas.len(), 1);
    }

    // --- Existing tests preserved ---

    #[test]
    fn cross_propagate_soft_transfers_activation() {
        let mut store = CrossEdgeStore::new();
        store.set(0, 1, 1.0);
        let result = cross_propagate_soft(&store, &[(0, 1.0)], 1.0);
        assert!(
            result
                .iter()
                .any(|&(j, v)| j == 1 && (v - 1.0).abs() < 1e-9)
        );
    }

    #[test]
    fn cross_propagate_soft_accumulates_from_multiple_sources() {
        let mut store = CrossEdgeStore::new();
        store.set(0, 2, 0.5);
        store.set(1, 2, 0.5);
        let result = cross_propagate_soft(&store, &[(0, 1.0), (1, 1.0)], 1.0);
        assert!(
            result
                .iter()
                .any(|&(j, v)| j == 2 && (v - 1.0).abs() < 1e-9)
        );
    }

    #[test]
    fn cross_propagate_soft_zero_without_edge() {
        let store = CrossEdgeStore::new();
        let result = cross_propagate_soft(&store, &[(0, 1.0)], 1.0);
        assert!(result.is_empty());
    }

    #[test]
    fn cross_strengthen_deltas_fires_on_class_match() {
        let mut c = cfg();
        c.require_class_match = true;
        let deltas = cross_strengthen_deltas(&[(0, Some(1))], &[(0, Some(1))], &c, 0, 1, None);
        assert_eq!(deltas.len(), 1);
    }

    #[test]
    fn cross_strengthen_deltas_blocked_on_class_mismatch() {
        let mut c = cfg();
        c.require_class_match = true;
        let deltas = cross_strengthen_deltas(&[(0, Some(1))], &[(0, Some(2))], &c, 0, 1, None);
        assert_eq!(deltas.len(), 0);
    }

    #[test]
    fn cross_strengthen_deltas_blocked_on_unlabelled() {
        let mut c = cfg();
        c.require_class_match = false;
        let deltas = cross_strengthen_deltas(&[(0, None)], &[(0, Some(1))], &c, 0, 1, None);
        assert_eq!(deltas.len(), 0);
    }

    #[test]
    fn cross_strengthen_deltas_fires_without_class_match_when_disabled() {
        let mut c = cfg();
        c.require_class_match = false;
        let deltas = cross_strengthen_deltas(&[(0, Some(1))], &[(0, Some(2))], &c, 0, 1, None);
        assert_eq!(deltas.len(), 1);
        let deltas2 = cross_strengthen_deltas(&[(0, None)], &[(0, Some(2))], &c, 0, 1, None);
        assert_eq!(deltas2.len(), 0);
    }

    // --- Forward index tests ---

    #[test]
    fn targets_uses_forward_index_not_scan() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 1.0);
        s.set(0, 1, 0.5);
        s.set(1, 2, 0.8);

        let mut t0: Vec<(usize, f64)> = CrossStore::targets(&s, 0).collect();
        t0.sort_unstable_by_key(|&(j, _)| j);
        assert_eq!(t0, vec![(0, 1.0), (1, 0.5)]);

        let t1: Vec<(usize, f64)> = CrossStore::targets(&s, 1).collect();
        assert_eq!(t1, vec![(2, 0.8)]);

        let t99: Vec<(usize, f64)> = CrossStore::targets(&s, 99).collect();
        assert!(t99.is_empty());
    }

    #[test]
    fn forward_index_consistent_after_set_zero() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 0.8);
        s.set(0, 1, 0.0); // remove
        let t: Vec<(usize, f64)> = CrossStore::targets(&s, 0).collect();
        assert!(t.is_empty());
    }

    #[test]
    fn forward_index_consistent_after_prune_below() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 0.5);
        s.set(0, 2, 0.3);
        CrossStore::prune_below(&mut s, 0.4); // removes (0,2)
        let mut t: Vec<(usize, f64)> = CrossStore::targets(&s, 0).collect();
        t.sort_unstable_by_key(|&(j, _)| j);
        assert_eq!(t, vec![(1, 0.5)]);
    }

    #[test]
    fn forward_index_consistent_after_prune_inactive() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 1.0);
        s.set(0, 2, 1.0);
        CrossStore::touch(&mut s, 0, 1, 5);
        // (0,2) untouched → last_active=0, current=10, p1=5 → 10-0=10>5 → pruned
        CrossStore::prune_inactive(&mut s, 10, 5);
        let mut t: Vec<(usize, f64)> = CrossStore::targets(&s, 0).collect();
        t.sort_unstable_by_key(|&(j, _)| j);
        assert_eq!(t, vec![(1, 1.0)]);
    }

    #[test]
    fn forward_index_consistent_after_reindex() {
        let mut s = CrossEdgeStore::new();
        s.set(1, 1, 0.7);
        s.reindex(&[None, Some(0)], &[None, Some(0)]);
        let t: Vec<(usize, f64)> = CrossStore::targets(&s, 0).collect();
        assert_eq!(t.len(), 1);
        assert!((t[0].1 - 0.7).abs() < 1e-9);
        assert_eq!(t[0].0, 0); // old j=1 → new j=0
    }

    #[test]
    fn forward_index_consistent_after_apply_increments_new_edge() {
        let mut s = CrossEdgeStore::new();
        let c = CrossSokmConfig::default();
        CrossStore::apply_increments(&mut s, &[(0, 3, c.delta)], &c);
        let t: Vec<(usize, f64)> = CrossStore::targets(&s, 0).collect();
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].0, 3);
    }

    #[test]
    fn serde_round_trip_rebuilds_forward_index() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 0.8);
        s.set(0, 2, 0.4);
        s.set(1, 3, 0.6);

        let json = serde_json::to_string(&s).expect("serialize");
        // forward must NOT appear in the JSON (it is a derived index)
        assert!(
            !json.contains("forward"),
            "forward must not be serialized: {json}"
        );

        let s2: CrossEdgeStore = serde_json::from_str(&json).expect("deserialize");
        let mut t0: Vec<(usize, f64)> = CrossStore::targets(&s2, 0).collect();
        t0.sort_unstable_by_key(|&(j, _)| j);
        assert_eq!(t0, vec![(1, 0.8), (2, 0.4)]);
        let t1: Vec<(usize, f64)> = CrossStore::targets(&s2, 1).collect();
        assert_eq!(t1, vec![(3, 0.6)]);
    }

    #[test]
    fn cross_store_reindex_drops_extinct_edges() {
        let mut store = CrossEdgeStore::new();
        store.set(0, 0, 1.0);
        store.reindex(&[None], &[Some(0)]);
        assert_eq!(store.edge_count(), 0);
    }

    #[test]
    fn cross_store_reindex_remaps_survivors() {
        let mut store = CrossEdgeStore::new();
        store.set(1, 0, 0.5);
        store.reindex(&[None, Some(0)], &[Some(0)]);
        assert_eq!(store.edge_count(), 1);
        assert!((store.get(0, 0) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn targets_iterator_yields_correct_items_after_set() {
        let mut s = CrossEdgeStore::new();
        s.set(2, 7, 0.9);
        s.set(2, 3, 0.4);
        let mut items: Vec<(usize, f64)> = CrossStore::targets(&s, 2).collect();
        items.sort_unstable_by_key(|&(j, _)| j);
        assert_eq!(items, vec![(3, 0.4), (7, 0.9)]);
    }

    #[test]
    fn sources_iterator_yields_correct_items_after_set() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 5, 0.6);
        s.set(3, 5, 0.2);
        let mut items: Vec<(usize, f64)> = CrossStore::sources(&s, 5).collect();
        items.sort_unstable_by_key(|&(i, _)| i);
        assert_eq!(items, vec![(0, 0.6), (3, 0.2)]);
    }

    #[test]
    fn reverse_index_consistent_after_prune() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 0.5);
        s.set(1, 1, 0.3);
        CrossStore::prune_below(&mut s, 0.4);
        let srcs: Vec<_> = CrossStore::sources(&s, 1).collect();
        assert_eq!(srcs.len(), 1);
        assert_eq!(srcs[0].0, 0);
    }

    #[test]
    fn reverse_index_consistent_after_set_zero() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 1, 0.8);
        s.set(0, 1, 0.0); // remove
        let srcs: Vec<_> = CrossStore::sources(&s, 1).collect();
        assert!(srcs.is_empty());
    }

    #[test]
    fn reverse_index_consistent_after_reindex() {
        let mut s = CrossEdgeStore::new();
        s.set(0, 0, 1.0);
        s.set(1, 0, 0.5);
        // remove index 0 from modal1
        s.reindex(&[None, Some(0)], &[Some(0)]);
        // only old i=1→j=0 survives as (0,0)
        let srcs: Vec<_> = CrossStore::sources(&s, 0).collect();
        assert_eq!(srcs.len(), 1);
        assert_eq!(srcs[0].0, 0);
    }

    #[test]
    fn cross_strengthen_deltas_alignment_fires_on_declared_equivalence() {
        // src_modal=0 class=1, dst_modal=1 class=2 — different ids, declared equivalent.
        let mut alignment = ClassAlignment::default();
        alignment.declare(0, 1, 1, 2);
        let cfg = CrossSokmConfig {
            require_class_match: true,
            ..cfg()
        };
        let modal1 = vec![(0usize, Some(1u32))];
        let modal2 = vec![(0usize, Some(2u32))];
        let deltas = cross_strengthen_deltas(&modal1, &modal2, &cfg, 0, 1, Some(&alignment));
        assert_eq!(deltas.len(), 1, "aligned pair must fire");
    }

    #[test]
    fn cross_strengthen_deltas_alignment_no_fire_without_declaration() {
        let alignment = ClassAlignment::default(); // empty
        let cfg = CrossSokmConfig {
            require_class_match: true,
            ..cfg()
        };
        let modal1 = vec![(0usize, Some(1u32))];
        let modal2 = vec![(0usize, Some(2u32))];
        let deltas = cross_strengthen_deltas(&modal1, &modal2, &cfg, 0, 1, Some(&alignment));
        assert!(deltas.is_empty(), "undeclared pair must not fire");
    }

    #[test]
    fn cross_strengthen_deltas_alignment_not_consulted_when_require_class_match_false() {
        // alignment is Some but require_class_match=false — alignment irrelevant.
        let alignment = ClassAlignment::default();
        let cfg = CrossSokmConfig {
            require_class_match: false,
            ..cfg()
        };
        let modal1 = vec![(0usize, Some(1u32))];
        let modal2 = vec![(0usize, Some(2u32))];
        let deltas = cross_strengthen_deltas(&modal1, &modal2, &cfg, 0, 1, Some(&alignment));
        assert_eq!(
            deltas.len(),
            1,
            "require_class_match=false fires regardless of alignment"
        );
    }

    #[test]
    fn cross_strengthen_deltas_alignment_none_behaves_as_before() {
        // alignment=None — existing behaviour unchanged.
        let cfg = CrossSokmConfig {
            require_class_match: true,
            ..cfg()
        };
        let modal1 = vec![(0usize, Some(1u32))];
        let modal2 = vec![(0usize, Some(1u32))]; // same id — fires
        let deltas = cross_strengthen_deltas(&modal1, &modal2, &cfg, 0, 1, None);
        assert_eq!(deltas.len(), 1);
    }

    #[test]
    fn cross_strengthen_deltas_raw_equality_is_fast_path() {
        // Same class id — fires even without alignment declaration.
        let alignment = ClassAlignment::default();
        let cfg = CrossSokmConfig {
            require_class_match: true,
            ..cfg()
        };
        let modal1 = vec![(0usize, Some(5u32))];
        let modal2 = vec![(0usize, Some(5u32))];
        let deltas = cross_strengthen_deltas(&modal1, &modal2, &cfg, 0, 1, Some(&alignment));
        assert_eq!(
            deltas.len(),
            1,
            "raw equality fires without alignment lookup"
        );
    }
}
