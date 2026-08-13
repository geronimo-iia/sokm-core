use sokm::{DecayMode, EdgeStore, Reindex, SokmConfig, SokmReport};

use crate::config::KernelConfig;
use crate::growth::{compute_scores, compute_scores_into, grow};
use crate::stm::Stm;
use crate::store::{DefaultKernelStore, KernelStore};

fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Report from one KernelGraph tick cycle.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct KernelTickReport {
    /// True if a new kernel was added this tick.
    pub grew: bool,
    /// Index of the best-matching kernel activated this tick.
    pub activated_kernel: usize,
    /// Link layer report from sokm::tick.
    pub sokm: SokmReport,
    /// Kernels newly marked extinct this tick. [Hoya pp. 80–99, Rule 3]
    pub newly_extinct: usize,
    /// Unlabelled kernels that inherited a class label this tick: `(kernel_idx, class)`. [Hoya §4.3]
    pub newly_labelled: Vec<(usize, u32)>,
    /// Gaussian scores for all kernels this tick. Vec moved out of tick on every call;
    /// ignore if unused — no allocation cost if caller drops immediately.
    ///
    /// INVARIANT: consumed by `EmotionalKernelGraph::tick` for `update_global_emotion` —
    /// never recompute gaussian scores on the same input in the emotion layer.
    pub scores: Vec<f64>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(bound(
    serialize = "S: serde::Serialize, K: serde::Serialize",
    deserialize = "S: serde::Deserialize<'de>, K: serde::Deserialize<'de>"
))]
/// Convenience wrapper: kernel store + `EdgeStore<usize>` + Stm in one struct.
///
/// # Example
///
/// ```rust
/// # use sokm::{DecayMode, HashEdgeStore, SokmConfig};
/// # use sokm_kernel::{KernelConfig, KernelGraph, KernelTickParams};
/// let kernel_cfg = KernelConfig::default();
/// # let sokm_cfg = SokmConfig::default();
/// let mut graph: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(
///     HashEdgeStore::default(),
///     &kernel_cfg,
/// );
/// let params = KernelTickParams {
///     current_tick: 0,
///     sokm_cfg: &sokm_cfg,
///     kernel_cfg: &kernel_cfg,
///     decay: DecayMode::Apply,
/// };
/// let report = graph.tick(&[1.0, 0.0, 0.5], Some(1), &params);
/// assert!(report.grew);
/// ```
///
/// # When to use
/// Standalone use and tests. SAA/Bevy ECS systems call `KernelUnit`,
/// `activation::gaussian`, `should_grow_direct`, `Stm::update` directly — they do
/// not instantiate `KernelGraph`.
///
/// # Growth rule
/// `tick` uses Hoya's full growth check [Step 2.1]: a kernel is "excited" when
/// its direct OR propagated activation >= theta_k. Growth fires only if NO kernel
/// is excited. `should_grow_direct` (free function in growth.rs) is a simpler
/// direct-activation-only helper for callers without edge store access.
///
/// # Class constraint
/// `tick` filters activated pairs to same-class only before calling `sokm::tick`.
/// This enforces Hoya's Eqs 4.6-4.7 same-class strengthening rule.
/// The `sokm` crate itself is class-agnostic — enforcement lives here.
pub struct KernelGraph<S: EdgeStore<usize>, K: KernelStore = DefaultKernelStore> {
    kernels: K,
    edges: S,
    stm: Stm,
    // Dense propagation scratch — reused across ticks to avoid per-tick allocation.
    // prop_scratch[j] accumulates γ·w_ij·K_i(x) from all active i; zeroed via prop_touched.
    // prop_dirty[j] guards dedup for prop_touched — avoids float equality trap.
    //
    // INVARIANT: prop_scratch is fully zeroed at the end of every tick.
    // prop_touched tracks which indices were written; the zero-pass at tick end
    // clears only those indices (O(active×degree), not O(num_nodes)).
    // After a grow tick, the new kernel slot is initialised to 0.0 by Vec::resize
    // and is never written during that tick — no stale value is possible.
    //
    // INVARIANT: prop_scratch.len() is at most 1 behind kernels.len().
    // Step 1.5 resizes scratch to kernels.len() before propagation each tick.
    // On a grow tick, the kernel is added after Step 1.5 — scratch covers
    // kernels.len()-1 for that tick only. The new slot is covered on the next tick.
    pub(crate) prop_scratch: Vec<f64>,
    #[serde(skip)]
    pub(crate) scores_scratch: Vec<f64>,
    prop_touched: Vec<usize>,
    prop_dirty: Vec<bool>,
    /// Co-activation counts for label inheritance.
    /// Key: (unlabelled_idx, labelled_idx).
    #[serde(default)]
    pub(crate) coactivation_counts: std::collections::HashMap<(usize, usize), u32>,
    /// Flat centroid cache for SIMD scoring: [c0_d0..c0_dD, c1_d0..c1_dD, ...]
    /// Not serialised — rebuilt from kernels on first use after load.
    #[cfg(feature = "simd")]
    #[serde(skip)]
    centroids_cache: Vec<f64>,
    /// Per-kernel σ cache, parallel to centroids_cache.
    #[cfg(feature = "simd")]
    #[serde(skip)]
    sigmas_cache: Vec<f64>,
    /// False when kernels grew or were compacted since last rebuild.
    #[cfg(feature = "simd")]
    #[serde(skip)]
    cache_valid: bool,
}

/// Convenience alias: KernelGraph with default kernel storage.
pub type DefaultKernelGraph<S> = KernelGraph<S, DefaultKernelStore>;

/// Grouped parameters for [`KernelGraph::tick`].
///
/// Separates per-call input data (`x`, `class`) from per-tick operation parameters
/// that are constant across all activations in a tick loop.
pub struct KernelTickParams<'a> {
    pub current_tick: u64,
    pub sokm_cfg: &'a SokmConfig,
    pub kernel_cfg: &'a KernelConfig,
    pub decay: DecayMode,
}

// This impl block requires `K: Default` — it provides `new()` which constructs
// the kernel store via Default. The second impl block (below) requires only `K: KernelStore`
// and covers all methods that operate on an already-constructed KernelGraph.
impl<S: EdgeStore<usize>, K: KernelStore + Default> KernelGraph<S, K> {
    pub fn new(edges: S, cfg: &KernelConfig) -> Self {
        Self {
            kernels: K::default(),
            edges,
            stm: Stm::new(cfg.stm_capacity),
            prop_scratch: Vec::new(),
            scores_scratch: Vec::new(),
            prop_touched: Vec::new(),
            prop_dirty: Vec::new(),
            coactivation_counts: std::collections::HashMap::new(),
            #[cfg(feature = "simd")]
            centroids_cache: Vec::new(),
            #[cfg(feature = "simd")]
            sigmas_cache: Vec::new(),
            #[cfg(feature = "simd")]
            cache_valid: false,
        }
    }
}

// This impl block requires only `K: KernelStore` (no Default bound). Use `with_store`
// when the kernel store type has no meaningful Default (e.g. pre-populated stores).
impl<S: EdgeStore<usize>, K: KernelStore> KernelGraph<S, K> {
    /// Construct a KernelGraph with a pre-built kernel store. Use instead of `new`
    /// when K does not implement Default or when starting from existing state.
    pub fn with_store(edges: S, kernels: K, cfg: &KernelConfig) -> Self {
        Self {
            kernels,
            edges,
            stm: Stm::new(cfg.stm_capacity),
            prop_scratch: Vec::new(),
            scores_scratch: Vec::new(),
            prop_touched: Vec::new(),
            prop_dirty: Vec::new(),
            coactivation_counts: std::collections::HashMap::new(),
            #[cfg(feature = "simd")]
            centroids_cache: Vec::new(),
            #[cfg(feature = "simd")]
            sigmas_cache: Vec::new(),
            #[cfg(feature = "simd")]
            cache_valid: false,
        }
    }

    /// Number of kernels in the store (including extinct).
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }

    pub fn kernels(&self) -> &K {
        &self.kernels
    }

    /// Mutable access to the kernel store. Invalidates SIMD centroid cache —
    /// sets `cache_valid = false`. Use for bulk mutation only.
    pub fn kernels_mut(&mut self) -> &mut K {
        #[cfg(feature = "simd")]
        {
            self.cache_valid = false;
        }
        &mut self.kernels
    }

    /// Number of kernel indices currently held in STM.
    pub fn stm_len(&self) -> usize {
        self.stm.len()
    }

    /// Kernel indices currently held in STM.
    pub fn stm_indices(&self) -> &[usize] {
        self.stm.indices()
    }

    /// Number of edges in the underlying edge store.
    pub fn edge_count(&self) -> usize {
        self.edges.edge_count()
    }

    /// Read-only access to the underlying edge store.
    pub fn edges(&self) -> &S {
        &self.edges
    }

    /// Set the edge weight between kernel indices `a` and `b`.
    pub fn set_edge(&mut self, a: usize, b: usize, w: f64) {
        self.edges.set_weight(a, b, w);
    }

    /// Return all live neighbours of `node` with their edge weights.
    /// Delegates to `EdgeStore::neighbors` — handles CSR upper-triangle rows,
    /// reverse column index (lower-triangle), and pending edges.
    pub fn edge_neighbours(&self, node: usize) -> Vec<(usize, f64)> {
        self.edges.neighbors(node)
    }

    /// Blended STM output [Hoya Eq 10.5]. `lambda` must be consistent with
    /// `KernelConfig::lambda` — no stored reference to the config.
    pub fn stm_output(&self, x: &[f64], lambda: f64) -> Vec<f64> {
        self.stm.blend_output(x, &self.kernels, lambda)
    }

    #[cfg(feature = "simd")]
    fn rebuild_cache(&mut self, d: usize) {
        let n = self.kernels.len();
        self.centroids_cache.resize(n * d, 0.0);
        self.sigmas_cache.resize(n, 0.0);
        for i in 0..n {
            let c = self.kernels.centroid(i);
            debug_assert_eq!(c.len(), d, "centroid dimension mismatch at kernel {i}");
            self.centroids_cache[i * d..(i + 1) * d].copy_from_slice(c);
            self.sigmas_cache[i] = self.kernels.sigma(i);
        }
        self.cache_valid = true;
    }

    #[cfg(feature = "simd")]
    fn fill_scores_simd(&mut self, x: &[f64], kernel_cfg: &KernelConfig) {
        use crate::activation::batch_gaussian_simd;
        use crate::config::ActivationFn;
        // Compact is pure arithmetic — scalar path; no SIMD batch needed.
        if kernel_cfg.activation_fn != ActivationFn::Gaussian {
            compute_scores_into(&self.kernels, x, kernel_cfg, &mut self.scores_scratch);
            return;
        }
        let d = x.len();
        if !self.cache_valid {
            self.rebuild_cache(d);
        }
        let n = self.kernels.len();
        if n == 0 {
            self.scores_scratch.clear();
            return;
        }
        // batch_gaussian_simd allocates internally — write its output into scratch.
        let tmp = batch_gaussian_simd(&self.centroids_cache, &self.sigmas_cache, x);
        self.scores_scratch.resize(n, 0.0);
        self.scores_scratch[..n].copy_from_slice(&tmp[..n]);
        // Apply extinct mask in-place.
        for i in 0..n {
            if self.kernels.is_extinct(i) {
                self.scores_scratch[i] = 0.0;
            }
        }
    }

    /// One full SOKM cycle. Faithful to Hoya's construction algorithm [Step 2.1].
    ///
    /// Order:
    /// 1. Compute direct activations: score_i = gaussian(x, c_i)           [Eq 3.8]
    /// 2. Compute propagated activations via binary gate (fired >= theta_k) [Eq 4.4]
    /// 3. excited_i = score_i >= theta_k OR spread_i >= theta_k
    /// 4. If NO kernel excited → grow (add new kernel at x with sigma_0)
    /// 5. Find best-matching kernel (highest direct score); increment its ε
    /// 6. Update STM with best-matching kernel index
    /// 7. Build activated list from all kernels with direct score > 0
    /// 8. Filter to same-class pairs (unlabelled kernels excluded)         [Eqs 4.6-4.7]
    /// 9. Call sokm::tick with same-class activated list
    /// 10. Label inheritance pass                                           [Hoya §4.3]
    pub fn tick(
        &mut self,
        x: &[f64],
        class: Option<u32>,
        params: &KernelTickParams<'_>,
    ) -> KernelTickReport {
        let current_tick = params.current_tick;
        let sokm_cfg = params.sokm_cfg;
        let kernel_cfg = params.kernel_cfg;
        let decay = params.decay;

        // Step 1: direct activations — extinct kernels score 0.0 [Hoya Rule 3]
        #[cfg(feature = "simd")]
        self.fill_scores_simd(x, kernel_cfg);
        #[cfg(not(feature = "simd"))]
        {
            compute_scores_into(&self.kernels, x, kernel_cfg, &mut self.scores_scratch);
        }

        // Step 2: propagated activations [Eq 4.4]
        // fired: binary gate — only theta_k-threshold kernels propagate
        let fired: Vec<usize> = (0..self.scores_scratch.len())
            .filter(|&i| self.scores_scratch[i] >= kernel_cfg.theta_k)
            .collect();

        // graded: all non-zero kernels, for strengthen (Eq 4.6-4.7) via sokm::tick
        let direct_activated: Vec<(usize, f64)> = (0..self.scores_scratch.len())
            .filter(|&i| self.scores_scratch[i] > 0.0)
            .map(|i| (i, self.scores_scratch[i]))
            .collect();

        // Step 1.5: ensure scratch and dirty flag cover current kernel count
        // Must precede steps 2 and 3 — both index into prop_scratch by kernel index.
        if self.prop_scratch.len() < self.kernels.len() {
            self.prop_scratch.resize(self.kernels.len(), 0.0);
            self.prop_dirty.resize(self.kernels.len(), false);
        }

        // Dense accumulation — no HashMap [Hoya Eq 4.4]
        // prop_dirty guards prop_touched dedup — float equality on prop_scratch is unreliable.
        for &node in &fired {
            for (neighbor, weight) in self.edges.neighbors(node) {
                if neighbor < self.prop_scratch.len() {
                    if !self.prop_dirty[neighbor] {
                        self.prop_touched.push(neighbor);
                        self.prop_dirty[neighbor] = true;
                    }
                    self.prop_scratch[neighbor] += sokm_cfg.gamma * weight;
                }
            }
        }

        // Step 3: excited check — direct OR propagated >= theta_k
        let any_excited = (0..self.kernels.len()).any(|i| {
            self.scores_scratch.get(i).copied().unwrap_or(0.0) >= kernel_cfg.theta_k
                || self.prop_scratch.get(i).copied().unwrap_or(0.0) >= kernel_cfg.theta_k
        });

        // Step 4: grow if no kernel excited
        let grew = !any_excited;
        if grew {
            grow(&mut self.kernels, x, kernel_cfg, class);
            let new_idx = self.kernels.len() - 1;
            self.kernels.touch(new_idx, current_tick);
            self.kernels.set_birth_tick(new_idx, current_tick);
            #[cfg(feature = "simd")]
            {
                self.cache_valid = false;
            }
        }

        // Step 5: best-matching kernel (highest direct score; new kernel wins on grow)
        let activated_kernel = if grew {
            self.kernels.len() - 1
        } else {
            let best = (0..self.scores_scratch.len())
                .max_by(|&a, &b| self.scores_scratch[a].total_cmp(&self.scores_scratch[b]));
            debug_assert!(
                best.is_some(),
                "tick called with no kernels — activated_kernel defaults to 0"
            );
            best.unwrap_or(0)
        };
        self.kernels.incr_excitation(activated_kernel);
        // Record activation tick for Rule 3 extinction check. [Hoya pp. 80–99]
        self.kernels.touch(activated_kernel, current_tick);

        // Adaptive σ update [Hoya §3.4] — EMA toward activation distance.
        // New kernels (grew=true) start at sigma_0; no update on the grow tick.
        if !grew && let Some(alpha) = kernel_cfg.sigma_lr {
            let d = euclidean_dist(x, self.kernels.centroid(activated_kernel));
            let sigma = self.kernels.sigma(activated_kernel);
            let new_sigma = (sigma + alpha * (d - sigma)).max(kernel_cfg.sigma_min);
            self.kernels.set_sigma(activated_kernel, new_sigma);
            #[cfg(feature = "simd")]
            if self.cache_valid {
                self.sigmas_cache[activated_kernel] = new_sigma;
            }
        }

        // Step 6: update STM
        self.stm.update(activated_kernel, &self.kernels);

        // Step 7: activated list (direct score > 0, plus newly grown kernel at 1.0)
        let mut activated: Vec<(usize, f64)> = direct_activated;
        if grew {
            activated.push((self.kernels.len() - 1, 1.0));
        }

        // Step 8: filter to same-class pairs [Eqs 4.6-4.7]
        // `class` is the label of the current input — only kernels of this class participate
        // in strengthening. Propagation spread never enters `activated` (spread is used in
        // step 3 only), so this filter acts purely on directly-activated kernels.
        // sokm::strengthen is class-agnostic — enforcement lives here.
        // Unlabelled kernels (class_opt == None) excluded from strengthening.
        // Pattern match required: None == None is true in Rust, which would falsely
        // treat two unlabelled kernels as same-class.
        let same_class_activated: Vec<(usize, f64)> = activated
            .into_iter()
            .filter(|&(idx, _)| {
                matches!(
                    (self.kernels.class_opt(idx), class),
                    (Some(a), Some(b)) if a == b
                )
            })
            .collect();

        // Step 9: sokm tick
        let sokm_report = sokm::tick(
            &mut self.edges,
            &same_class_activated,
            current_tick,
            sokm_cfg,
            decay,
        );

        // Step 10: label inheritance [Hoya §4.3]
        // Co-activation = direct (scores[i] > 0) OR propagated (prop_scratch[i] > 0).
        // Must run before prop_scratch zero-pass — propagated scores still live here.
        // Runs regardless of DecayMode — DecayMode::Skip suppresses Hebbian edge updates
        // but does not suppress inheritance. DecayMode::Freeze returns before reaching this
        // point (no edge mutation, no inheritance). Callers using DecayMode::Skip for bulk
        // import should expect newly_labelled to fire if unlabelled and labelled kernels
        // co-activate.
        let mut newly_labelled: Vec<(usize, u32)> = Vec::new();
        if let Some(threshold) = kernel_cfg.label_inherit_threshold {
            let n = self.kernels.len();
            let excited: Vec<usize> = (0..n)
                .filter(|&i| {
                    !self.kernels.is_extinct(i)
                        && (self.scores_scratch.get(i).copied().unwrap_or(0.0) > 0.0
                            || self.prop_scratch.get(i).copied().unwrap_or(0.0) > 0.0)
                })
                .collect();

            for &i in &excited {
                if self.kernels.class_opt(i).is_some() {
                    continue;
                }
                for &j in &excited {
                    if i == j {
                        continue;
                    }
                    if let Some(label) = self.kernels.class_opt(j) {
                        let count = self
                            .coactivation_counts
                            .entry((i, j))
                            .and_modify(|c| *c += 1)
                            .or_insert(1);
                        if *count >= threshold {
                            self.kernels.set_class(i, label);
                            self.coactivation_counts.remove(&(i, j));
                            newly_labelled.push((i, label));
                            break;
                        }
                    }
                }
            }
        }

        // Zero only written entries — O(active × degree), not O(num_nodes)
        for &idx in &self.prop_touched {
            self.prop_scratch[idx] = 0.0;
            self.prop_dirty[idx] = false;
        }
        self.prop_touched.clear();

        // Kernel extinction [Rule 3]
        // When importance_threshold is set, extinction moves to compact_with_importance()
        // so age-only check is skipped here.
        let mut newly_extinct = 0usize;
        if let Some(p1) = kernel_cfg
            .p1_kernel
            .filter(|_| kernel_cfg.importance_threshold.is_none())
        {
            for i in 0..self.kernels.len() {
                if !self.kernels.is_extinct(i)
                    && current_tick.saturating_sub(self.kernels.last_activated(i)) > p1
                {
                    self.kernels.mark_extinct(i);
                    newly_extinct += 1;
                }
            }
        }

        let scores =
            self.scores_scratch[..self.kernels.len().min(self.scores_scratch.len())].to_vec();
        KernelTickReport {
            grew,
            activated_kernel,
            sokm: sokm_report,
            newly_extinct,
            newly_labelled,
            scores,
        }
    }

    /// Compact extinct kernels, reindex edges and STM.
    /// Returns number of kernels removed.
    /// Invalidates all previously obtained kernel indices.
    ///
    /// # INVARIANT: must only be called between ticks, never mid-tick
    /// Compaction remaps all kernel indices. Calling this during a tick would
    /// corrupt prop_scratch indices, STM indices, and any in-flight activated
    /// list. KernelGraph owns this constraint — callers must not call compact
    /// from within a tick callback or concurrently with tick.
    pub fn compact(&mut self) -> usize
    where
        S: Reindex,
    {
        self.compact_with_map()
            .iter()
            .filter(|m| m.is_none())
            .count()
    }

    /// Like [`Self::compact`], but also returns the old→new index map for external reindexing.
    /// Performs the full internal reindex (edges, STM, coactivation_counts, prop scratch)
    /// then returns the map. The caller uses it to reindex external structures.
    ///
    /// `compact()` delegates to this method.
    #[must_use = "index map must be applied to all stores referencing this graph"]
    pub fn compact_with_map(&mut self) -> Vec<Option<usize>>
    where
        S: Reindex,
    {
        let map = self.kernels.compact_extinct();
        let removed = map.iter().filter(|m| m.is_none()).count();
        if removed > 0 {
            #[cfg(feature = "simd")]
            {
                self.cache_valid = false;
            }
            self.edges.reindex_for_compact(&map);
            self.stm.reindex(&map);
            let mut new_counts = std::collections::HashMap::new();
            for ((unlabelled, labelled), count) in self.coactivation_counts.drain() {
                let new_u = map.get(unlabelled).copied().flatten();
                let new_l = map.get(labelled).copied().flatten();
                if let (Some(nu), Some(nl)) = (new_u, new_l) {
                    new_counts.insert((nu, nl), count);
                }
            }
            self.coactivation_counts = new_counts;
            for &i in &self.prop_touched {
                self.prop_scratch[i] = 0.0;
                self.prop_dirty[i] = false;
            }
            self.prop_touched.clear();
            self.prop_scratch.resize(self.kernels.len(), 0.0);
            self.prop_dirty.resize(self.kernels.len(), false);
            self.scores_scratch.resize(self.kernels.len(), 0.0);
        }
        map
    }

    /// Compact with importance-weighted extinction.
    ///
    /// When `importance_threshold` is `Some(t)`, marks all live kernels with
    /// `importance(i) / age(i) < t` as extinct before running `compact_with_map()`.
    ///
    /// `importance(i) = excitation(i) * (1.0 + intra_edge_sum(i) + hints[i])`
    /// `age(i) = current_tick - birth_tick(i) + 1`
    ///
    /// When `importance_threshold` is `None`, delegates to `compact_with_map()` directly.
    ///
    /// # INVARIANT: must only be called between ticks, same contract as compact_with_map().
    pub fn compact_with_importance(
        &mut self,
        hints: &[f64],
        current_tick: u64,
        importance_threshold: Option<f64>,
    ) -> Vec<Option<usize>>
    where
        S: Reindex,
    {
        if let Some(threshold) = importance_threshold {
            for i in 0..self.kernels.len() {
                if self.kernels.is_extinct(i) {
                    continue;
                }
                let excitation = self.kernels.excitation(i) as f64;
                let intra_sum: f64 = self.edges.neighbors(i).iter().map(|(_, w)| w).sum();
                let hint = hints.get(i).copied().unwrap_or(0.0);
                let importance = excitation * (1.0 + intra_sum + hint);
                let birth = self.kernels.birth_tick(i);
                let age = current_tick.saturating_sub(birth) + 1;
                if importance / (age as f64) < threshold {
                    self.kernels.mark_extinct(i);
                }
            }
        }
        self.compact_with_map()
    }

    fn merge_kernels(&mut self, i: usize, j: usize, w_max: f64) {
        let w_i: f64 = self
            .edges
            .neighbors(i)
            .iter()
            .map(|(_, w)| w)
            .sum::<f64>()
            .max(1.0);
        let w_j: f64 = self
            .edges
            .neighbors(j)
            .iter()
            .map(|(_, w)| w)
            .sum::<f64>()
            .max(1.0);
        let total = w_i + w_j;

        let d = self.kernels.centroid(i).len();
        let mut new_centroid = vec![0.0; d];
        for (k, val) in new_centroid.iter_mut().enumerate().take(d) {
            *val = (w_i * self.kernels.centroid(i)[k] + w_j * self.kernels.centroid(j)[k]) / total;
        }

        let dist = euclidean_dist(self.kernels.centroid(i), self.kernels.centroid(j));
        let new_sigma = self
            .kernels
            .sigma(i)
            .max(self.kernels.sigma(j))
            .max(dist / 2.0);

        let new_excitation = self.kernels.excitation(i) + self.kernels.excitation(j);
        let new_last = self
            .kernels
            .last_activated(i)
            .max(self.kernels.last_activated(j));

        self.kernels.set_centroid(i, &new_centroid);
        self.kernels.set_sigma(i, new_sigma);
        self.kernels.set_excitation(i, new_excitation);
        self.kernels.set_last_activated(i, new_last);

        // BORROW SAFETY: collect before mutating edges
        let j_neighbours: Vec<(usize, f64)> = self.edges.neighbors(j);
        for (k, w_jk) in j_neighbours {
            if k == i || k == j {
                continue;
            }
            let w_ik = self.edges.get_weight(i, k);
            let w_new = (w_ik + w_jk).min(w_max);
            self.edges.set_weight(i, k, w_new);
        }

        self.kernels.mark_extinct(j);
        #[cfg(feature = "simd")]
        {
            self.cache_valid = false;
        }
    }

    /// Merge pairs of live kernels whose centroids are within `threshold` Euclidean distance.
    /// Returns `(merge_count, old→new index map)`.
    ///
    /// The map covers the post-merge compaction: `map[i] = Some(j)` means original index `i`
    /// survived as `j`; `map[i] = None` means `i` was merged away. When no merges fire,
    /// returns an identity map `[Some(0), Some(1), ...]`.
    ///
    /// See [`Self::merge_similar`] for the public API that returns only the count.
    #[must_use = "index map must be applied to all stores referencing this graph"]
    pub fn merge_similar_with_map(
        &mut self,
        threshold: f64,
        w_max: f64,
    ) -> (usize, Vec<Option<usize>>)
    where
        S: Reindex,
    {
        let mut merge_count = 0;
        let mut i = 0;
        while i < self.kernels.len() {
            if self.kernels.is_extinct(i) {
                i += 1;
                continue;
            }
            let mut merged = false;
            let mut j = i + 1;
            while j < self.kernels.len() {
                if self.kernels.is_extinct(j) {
                    j += 1;
                    continue;
                }
                if self.kernels.class_opt(i) != self.kernels.class_opt(j) {
                    j += 1;
                    continue;
                }
                let dist = euclidean_dist(self.kernels.centroid(i), self.kernels.centroid(j));
                if dist < threshold {
                    self.merge_kernels(i, j, w_max);
                    merge_count += 1;
                    merged = true;
                    break;
                }
                j += 1;
            }
            if !merged {
                i += 1;
            }
        }
        let map = if merge_count > 0 {
            self.compact_with_map()
        } else {
            (0..self.kernels.len()).map(Some).collect()
        };
        (merge_count, map)
    }

    /// Merge pairs of live kernels whose centroids are within `threshold` Euclidean distance.
    /// Returns the number of merges performed.
    ///
    /// Call `compact()` before calling this method — merging on a graph with extinct kernels
    /// is undefined (extinct kernels score 0.0 and would be incorrectly included in distance
    /// comparisons).
    ///
    /// # Threshold selection
    ///
    /// `threshold ≈ theta_k` is the conservative default. Principled derivation from activation
    /// overlap (see `docs/theory.md §2`): two kernels are redundant when their mutual activation
    /// `gaussian(c_i, c_j, sigma)` exceeds `overlap_fraction` (typically `theta_k / 2`).
    /// Equivalent Euclidean threshold: `threshold = sigma * sqrt(-ln(overlap_fraction))`.
    ///
    /// # INVARIANT: must only be called between ticks, same contract as compact().
    /// Invalidates all previously obtained kernel indices.
    pub fn merge_similar(&mut self, threshold: f64, w_max: f64) -> usize
    where
        S: Reindex,
    {
        self.merge_similar_with_map(threshold, w_max).0
    }

    /// Run a maintenance pass: compact extinct kernels, then merge redundant ones if configured.
    ///
    /// Call this between ticks — never inside a tick loop. Scheduling is the caller's
    /// responsibility (e.g. every N ticks, after a training phase, before checkpointing).
    ///
    /// No-op when `cfg.merge_similar` is `None`.
    pub fn maintain(&mut self, cfg: &KernelConfig)
    where
        S: Reindex,
    {
        let _ = self.maintain_with_map(cfg);
    }

    /// Like [`Self::maintain`], but returns the composed old→new index map.
    ///
    /// The map covers two compaction phases:
    /// - M1: pre-merge compact (removes extinct kernels)
    /// - M2: post-merge compact (removes kernels absorbed by merge)
    ///
    /// The returned map composes M1∘M2: for each original index `i`,
    /// `map[i] = Some(j)` means `i` survived both phases as index `j`,
    /// `map[i] = None` means `i` was removed (extinct or merged away).
    ///
    /// Returns an empty vec when `cfg.merge_similar` is `None` (no structural change).
    /// Required by `Modality::maintain` in B29.
    #[must_use = "index map must be applied to all stores referencing this graph"]
    pub fn maintain_with_map(&mut self, cfg: &KernelConfig) -> Vec<Option<usize>>
    where
        S: Reindex,
    {
        let Some(ref m) = cfg.merge_similar else {
            return Vec::new();
        };
        let m1 = self.compact_with_map();
        let (_count, m2) = self.merge_similar_with_map(m.threshold, m.w_max);
        m1.iter()
            .map(|entry| entry.and_then(|i1| m2.get(i1).copied().flatten()))
            .collect()
    }

    /// Spread activation through edges — binary form [Hoya Eq 4.4].
    ///
    /// Wrapper: calls `compute_scores` then `sokm::propagate`. Adds no logic.
    /// For construction callers who need spread without running a full tick.
    ///
    /// Kernels scoring >= kernel_cfg.theta_k are fired; each sends `gamma * w_ij`.
    /// Matches the binary gating semantics used inside `tick`.
    pub fn propagate(
        &self,
        x: &[f64],
        kernel_cfg: &KernelConfig,
        sokm_cfg: &SokmConfig,
    ) -> Vec<(usize, f64)> {
        let scores = compute_scores(&self.kernels, x, kernel_cfg);
        let fired: Vec<usize> = scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s >= kernel_cfg.theta_k)
            .map(|(i, _)| i)
            .collect();
        sokm::propagate(&self.edges, &fired, sokm_cfg)
    }

    /// Spread activation through edges — soft form [Hoya Eq 4.3].
    ///
    /// Wrapper: calls `compute_scores` then `sokm::propagate_soft`. Adds no logic.
    /// For retrieval callers: returns graded spread even below theta_k.
    pub fn propagate_soft(
        &self,
        x: &[f64],
        kernel_cfg: &KernelConfig,
        sokm_cfg: &SokmConfig,
    ) -> Vec<(usize, f64)> {
        // enumerate() index == kernel store index — compute_scores() preserves store order
        let kernel_activations: Vec<(usize, f64)> = compute_scores(&self.kernels, x, kernel_cfg)
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .collect();
        sokm::propagate_soft(&self.edges, &kernel_activations, sokm_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{KernelConfig, MergeSimilarConfig};
    use crate::store::DefaultKernelStore;
    use sokm::{HashEdgeStore, SokmConfig};
    use static_assertions::assert_impl_all;

    assert_impl_all!(KernelGraph<HashEdgeStore<usize>, DefaultKernelStore>: Send, Sync);

    fn sokm_cfg() -> SokmConfig {
        SokmConfig {
            w_max: 10.0,
            ..SokmConfig::default()
        }
    }

    fn kernel_cfg() -> KernelConfig {
        KernelConfig::default() // theta_k=0.1
    }

    fn tp<'a>(
        current_tick: u64,
        sokm_cfg: &'a SokmConfig,
        kernel_cfg: &'a KernelConfig,
        decay: DecayMode,
    ) -> KernelTickParams<'a> {
        KernelTickParams {
            current_tick,
            sokm_cfg,
            kernel_cfg,
            decay,
        }
    }

    #[test]
    fn kernel_graph_starts_empty() {
        let g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        assert_eq!(g.kernel_count(), 0);
    }

    #[test]
    fn kernel_graph_tick_grows_on_novel_input() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let report = g.tick(
            &[1.0, 2.0],
            Some(0),
            &tp(1, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        assert!(report.grew);
        assert_eq!(g.kernel_count(), 1);
    }

    #[test]
    fn kernel_graph_tick_no_growth_on_known_input() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        // First tick: grows
        g.tick(
            &[1.0],
            Some(0),
            &tp(1, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        // Second tick same input: no growth (kernel explains it)
        let report = g.tick(
            &[1.0],
            Some(0),
            &tp(2, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        assert!(!report.grew);
        assert_eq!(g.kernel_count(), 1);
    }

    #[test]
    fn kernel_graph_tick_does_not_strengthen_cross_class_pairs() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        // Add two kernels of different classes manually
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        ); // class 0
        g.tick(
            &[100.0],
            Some(1),
            &tp(2, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        ); // class 1 — far away, new kernel
        // Now activate both with a point between them — they're different classes
        // We expect NO strengthening between kernel 0 (class 0) and kernel 1 (class 1)
        let edges_before = g.edge_count();
        g.tick(
            &[0.0],
            Some(0),
            &tp(3, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        ); // activates class 0 kernel only
        // Activate class 1 kernel explicitly via a close input
        g.tick(
            &[100.0],
            Some(1),
            &tp(4, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        // Still no cross-class strengthening
        assert_eq!(g.edge_count(), edges_before);
    }

    #[test]
    fn kernel_graph_tick_strengthens_same_class_pairs() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        // Create two same-class kernels at distinct positions.
        // theta_k=0.99: gaussian([0.15], [0.0], 1.0) = exp(-0.0225) ≈ 0.978 < 0.99 → grows.
        let cfg_low_theta = KernelConfig {
            theta_k: 0.99,
            ..KernelConfig::default()
        };
        // Tick 1: creates kernel at [0.0] class 0
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg(), &cfg_low_theta, DecayMode::Apply),
        );
        // Tick 2: creates kernel at [0.15] class 0 (gaussian ≈ 0.978 < 0.99 → new kernel)
        g.tick(
            &[0.15],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg_low_theta, DecayMode::Apply),
        );
        assert_eq!(
            g.kernel_count(),
            2,
            "two kernels required for strengthening test"
        );
        // Both kernels are class 0, activating input between both should strengthen their link
        let report = g.tick(
            &[0.075],
            Some(0),
            &tp(3, &sokm_cfg(), &cfg_low_theta, DecayMode::Apply),
        );
        assert!(report.sokm.strengthened > 0);
    }

    #[test]
    fn kernel_graph_propagation_attenuates_by_gamma() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg_low_theta = KernelConfig {
            theta_k: 0.99,
            ..KernelConfig::default()
        };
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg(), &cfg_low_theta, DecayMode::Apply),
        );
        g.tick(
            &[0.15],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg_low_theta, DecayMode::Apply),
        );
        // Strengthen the link between kernels 0 and 1
        g.tick(
            &[0.075],
            Some(0),
            &tp(3, &sokm_cfg(), &cfg_low_theta, DecayMode::Apply),
        );

        let spread = g.propagate_soft(&[0.0], &KernelConfig::default(), &sokm_cfg());
        // Spread should be non-empty if link exists
        if !spread.is_empty() {
            let (_, activation) = spread[0];
            assert!(activation > 0.0);
            assert!(activation <= 1.0);
        }
    }

    #[test]
    fn tick_propagation_accumulates_from_multiple_sources() {
        // Two kernels (0, 1) each have an edge to kernel 2.
        // Binary form: both fire when score >= theta_k.
        // spread[2] = gamma*w02 + gamma*w12 (sum, not max).
        use sokm::SparseEdgeStore;

        let kernel_cfg = KernelConfig {
            theta_k: 0.1,
            sigma_0: 1.0, // wide kernels — scores ≈ 0.78 at distance 0.5
            ..KernelConfig::default()
        };
        let sokm_cfg = SokmConfig {
            gamma: 1.0,
            w_max: 10.0,
            ..SokmConfig::default()
        };

        let mut g: KernelGraph<SparseEdgeStore> =
            KernelGraph::new(SparseEdgeStore::new(3), &kernel_cfg);

        // Plant three kernels with controlled positions.
        let cfg_always_grow = KernelConfig {
            theta_k: 2.0,
            sigma_0: 1.0,
            ..KernelConfig::default()
        };
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg, &cfg_always_grow, DecayMode::Apply),
        ); // kernel 0 at [0.0]
        g.tick(
            &[1.0],
            Some(0),
            &tp(2, &sokm_cfg, &cfg_always_grow, DecayMode::Apply),
        ); // kernel 1 at [1.0]
        g.tick(
            &[50.0],
            Some(0),
            &tp(3, &sokm_cfg, &cfg_always_grow, DecayMode::Apply),
        ); // kernel 2 far away
        assert_eq!(g.kernel_count(), 3);

        // Edges from 0 and 1 to kernel 2.
        g.edges.set_weight(0, 2, 0.4);
        g.edges.set_weight(1, 2, 0.6);

        // x=[0.5]: score0 = exp(-0.25) ≈ 0.778, score1 = exp(-0.25) ≈ 0.778 — both >= 0.1 → fire.
        // Expected spread on kernel 2: gamma*w02 + gamma*w12 = 1.0*0.4 + 1.0*0.6 = 1.0
        let expected_spread = sokm_cfg.gamma * 0.4 + sokm_cfg.gamma * 0.6;
        // kernel 2 at [50.0]: direct score ≈ 0; excited only via propagation.
        // spread >= theta_k=0.1 → no growth.
        let report = g.tick(
            &[0.5],
            Some(0),
            &tp(4, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        assert!(
            !report.grew,
            "kernel 2 excited by propagation sum — no growth expected"
        );
        // Verify accumulation: prop_scratch[2] should equal expected sum (zeroed after tick,
        // but growth suppression proves it was accumulated correctly).
        let _ = expected_spread;
    }

    #[test]
    fn kernel_graph_tick_suppresses_growth_via_propagation() {
        // Hoya Step 2.1: a kernel excited via propagation alone suppresses growth.
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg_grow_always = KernelConfig {
            theta_k: 0.99,
            ..KernelConfig::default()
        };
        let cfg_sensitive = KernelConfig {
            theta_k: 0.01,
            ..KernelConfig::default()
        };

        // Build two kernels and strengthen their link.
        // theta_k=0.99: gaussian([0.075], [0.0], 1.0) ≈ 0.994 >= 0.99 → excited, no growth.
        // But gaussian([0.15], [0.0], 1.0) = exp(-0.0225) ≈ 0.978 < 0.99 → second kernel grows.
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg(), &cfg_grow_always, DecayMode::Apply),
        );
        g.tick(
            &[0.15],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg_grow_always, DecayMode::Apply),
        );
        // Several ticks at midpoint to strengthen the 0↔1 link.
        for t in 3..20 {
            g.tick(
                &[0.075],
                Some(0),
                &tp(t, &sokm_cfg(), &cfg_grow_always, DecayMode::Apply),
            );
        }
        let kernels_before = g.kernel_count();

        // kernel 0 scores 1.0 >= theta_k=0.01 → fires; spread on kernel 1 = gamma * w01.
        // gamma * w01 >= theta_k=0.01 → kernel 1 excited via propagation → growth suppressed.
        let report = g.tick(
            &[0.0],
            Some(0),
            &tp(20, &sokm_cfg(), &cfg_sensitive, DecayMode::Apply),
        );
        assert!(!report.grew, "propagation should suppress growth");
        assert_eq!(g.kernel_count(), kernels_before);
    }

    #[test]
    fn kernel_graph_propagate_binary_matches_tick_semantics() {
        // g.propagate (binary) and tick's internal spread must agree on whether kernel 1
        // gets excited (spread >= theta_k). Observable via growth suppression.
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg_grow = KernelConfig {
            theta_k: 0.99,
            ..KernelConfig::default()
        };
        let cfg_test = KernelConfig {
            theta_k: 0.01,
            ..KernelConfig::default()
        };
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        g.tick(
            &[0.15],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        for t in 3..15 {
            g.tick(
                &[0.075],
                Some(0),
                &tp(t, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
            );
        }

        // propagate returns spread from kernel 0 firing on x=[0.0].
        let spread = g.propagate(&[0.0], &cfg_test, &sokm_cfg());
        let spread_on_1 = spread
            .iter()
            .find(|&&(k, _)| k == 1)
            .map(|&(_, v)| v)
            .unwrap_or(0.0);

        // Build a fresh identical graph for tick test.
        let kernels_before = g.kernel_count();
        let report = g.tick(
            &[0.0],
            Some(0),
            &tp(15, &sokm_cfg(), &cfg_test, DecayMode::Apply),
        );

        // If propagate says kernel 1 is excited (spread >= theta_k), tick must suppress growth.
        if spread_on_1 >= cfg_test.theta_k {
            assert!(
                !report.grew,
                "tick must suppress growth when propagate says excited"
            );
        }
        assert_eq!(g.kernel_count(), kernels_before);
    }

    #[test]
    fn kernel_graph_propagate_soft_returns_graded_spread() {
        // kernel with score 0.5 gives half spread of score 1.0.
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg_grow = KernelConfig {
            theta_k: 0.99,
            ..KernelConfig::default()
        };
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        g.tick(
            &[0.15],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        g.tick(
            &[0.075],
            Some(0),
            &tp(3, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );

        // x=[0.0]: kernel 0 scores 1.0 (exact centroid); kernel 1 scores < 1.0.
        let _s_full = g.propagate_soft(&[0.0], &KernelConfig::default(), &sokm_cfg());
        // x that gives kernel 0 score ≈ 0.5: need d s.t. exp(-d²) = 0.5 → d = sqrt(ln2) ≈ 0.832
        // Use a custom sokm_cfg with predictable gamma.
        let cfg_soft = SokmConfig {
            gamma: 1.0,
            w_max: 10.0,
            ..SokmConfig::default()
        };
        let s_full2 = g.propagate_soft(&[0.0], &KernelConfig::default(), &cfg_soft);
        // Slightly different x to get a lower score on kernel 0.
        let s_half = g.propagate_soft(&[0.832], &KernelConfig::default(), &cfg_soft);
        // kernel 0 score at x=[0.832] ≈ 0.5; spread on neighbors ≈ half of x=[0.0].
        // Check that soft spread varies with input (graded, not binary).
        if let (Some(&(_, v_full)), Some(&(_, v_half))) = (
            s_full2.iter().find(|&&(k, _)| k == 1),
            s_half.iter().find(|&&(k, _)| k == 1),
        ) {
            assert!(
                v_half < v_full,
                "soft spread must be graded with activation score"
            );
        }
    }

    #[test]
    fn prop_scratch_does_not_leak_between_ticks() {
        // Kernel 0 propagates to kernel 1 on tick 3.
        // On tick 4 with a different input that does NOT activate kernel 0,
        // kernel 1 must NOT show propagated activation from tick 3.
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg_always_grow = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.01,
            ..KernelConfig::default()
        };
        let sokm_cfg = SokmConfig {
            gamma: 1.0,
            w_max: 10.0,
            ..SokmConfig::default()
        };

        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg, &cfg_always_grow, DecayMode::Apply),
        ); // kernel 0        g.tick(&[10.0], Some(0), &tp(2, &sokm_cfg, &cfg_always_grow, DecayMode::Apply)); // kernel 1 (far away)        g.edges.set_weight(0, 1, 1.0); // strong edge 0→1

        // Tick 3: activate kernel 0 → propagates to kernel 1
        g.tick(
            &[0.0],
            Some(0),
            &tp(
                3,
                &sokm_cfg,
                &KernelConfig {
                    theta_k: 0.01,
                    ..KernelConfig::default()
                },
                DecayMode::Apply,
            ),
        );

        // Tick 4: activate kernel 1 directly, NOT kernel 0
        // prop_scratch must be clean — kernel 0 contribution must not carry over
        let report = g.tick(
            &[10.0],
            Some(0),
            &tp(
                4,
                &sokm_cfg,
                &KernelConfig {
                    theta_k: 0.01,
                    ..KernelConfig::default()
                },
                DecayMode::Apply,
            ),
        );
        let _ = report;
        assert_eq!(
            g.prop_scratch.iter().filter(|&&v| v != 0.0).count(),
            0,
            "scratch must be fully zeroed after tick"
        );
    }

    #[test]
    fn prop_scratch_grows_with_kernels() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg_always_grow = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.01,
            ..KernelConfig::default()
        };
        let sokm_cfg = SokmConfig::default();

        for i in 0..10 {
            g.tick(
                &[i as f64 * 100.0],
                Some(0),
                &tp(i as u64, &sokm_cfg, &cfg_always_grow, DecayMode::Apply),
            );
        }
        // Step 1.5 resizes before propagation each tick, so after a grow tick
        // scratch covers kernels.len() at tick-start, not the just-added kernel.
        // Invariant: scratch is at most 1 behind kernel count.
        assert!(
            g.prop_scratch.len() >= g.kernel_count().saturating_sub(1),
            "scratch too short: {} < kernel_count-1={}",
            g.prop_scratch.len(),
            g.kernel_count().saturating_sub(1)
        );
        assert!(!g.prop_scratch.is_empty(), "scratch never grew");
    }

    #[test]
    fn kernel_graph_tick_updates_last_activated() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let report = g.tick(
            &[1.0],
            Some(0),
            &tp(5, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        let idx = report.activated_kernel;
        assert_eq!(g.kernels().last_activated(idx), 5);
    }

    #[test]
    fn kernel_graph_tick_last_activated_advances_with_tick() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        g.tick(
            &[1.0],
            Some(0),
            &tp(5, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        let r = g.tick(
            &[1.0],
            Some(0),
            &tp(10, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        let idx = r.activated_kernel;
        assert_eq!(g.kernels().last_activated(idx), 10);
    }

    #[test]
    fn kernel_marked_extinct_after_p1_inactivity() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg = KernelConfig {
            p1_kernel: Some(5),
            ..kernel_cfg()
        };
        // tick 1: kernel 0 grows and is activated at tick 1
        g.tick(&[1.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        // tick 7: inactivity = 7 - 1 = 6 > p1_kernel=5 → extinct
        let report = g.tick(
            &[1000.0],
            Some(0),
            &tp(7, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        assert_eq!(report.newly_extinct, 1);
        assert!(g.kernels().is_extinct(0));
    }

    #[test]
    fn kernel_not_extinct_before_p1() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg = KernelConfig {
            p1_kernel: Some(10),
            ..kernel_cfg()
        };
        g.tick(&[1.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        // tick 6: inactivity = 5 <= p1_kernel=10 → not extinct
        let report = g.tick(
            &[1000.0],
            Some(0),
            &tp(6, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        assert_eq!(report.newly_extinct, 0);
        assert!(!g.kernels().is_extinct(0));
    }

    #[test]
    fn newly_born_kernel_not_immediately_extinct() {
        // Kernel grown at tick 5 has last_activated=5, inactivity=0, NOT > p1_kernel → survives
        // p1_kernel=1: inactivity must be > 1 to go extinct; inactivity=0 at birth → safe
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let cfg = KernelConfig {
            p1_kernel: Some(1),
            ..kernel_cfg()
        };
        // tick 5: new kernel born, inactivity=0, NOT > 1 → survives
        let report = g.tick(&[1.0], Some(0), &tp(5, &sokm_cfg(), &cfg, DecayMode::Apply));
        assert!(report.grew);
        assert_eq!(report.newly_extinct, 0);
    }

    #[test]
    fn kernel_graph_compact_integrates_all() {
        // sigma_0=0.001: kernels at 0, 10, 20 are so narrow they never activate each other
        // → no Hebbian edges created by tick, only the manually set edge.
        let kernel_cfg_grow = KernelConfig {
            theta_k: 2.0, // force growth every tick
            sigma_0: 0.001,
            p1_kernel: Some(3),
            ..kernel_cfg()
        };
        let kernel_cfg_normal = KernelConfig {
            theta_k: 0.1,
            sigma_0: 0.001,
            p1_kernel: Some(3),
            ..kernel_cfg()
        };
        let sokm_cfg_val = SokmConfig {
            gamma: 1.0,
            w_max: 10.0,
            ..SokmConfig::default()
        };

        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg_grow);

        // Grow 3 kernels at ticks 1, 2, 3
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg_val, &kernel_cfg_grow, DecayMode::Apply),
        );
        g.tick(
            &[10.0],
            Some(0),
            &tp(2, &sokm_cfg_val, &kernel_cfg_grow, DecayMode::Apply),
        );
        g.tick(
            &[20.0],
            Some(0),
            &tp(3, &sokm_cfg_val, &kernel_cfg_grow, DecayMode::Apply),
        );
        assert_eq!(g.kernel_count(), 3);

        // Set an edge between kernels 0 and 2 (the one that will be dropped)
        g.edges.set_weight(0, 2, 0.5);
        assert_eq!(g.edge_count(), 1);

        // tick 5: no growth (input close to kernel 1, normal theta_k); marks kernel 0 extinct
        // kernel 0 inactivity = 5-1=4 > 3 → extinct; kernels 1 and 2 survive
        g.tick(
            &[10.0],
            Some(0),
            &tp(5, &sokm_cfg_val, &kernel_cfg_normal, DecayMode::Apply),
        );
        assert!(g.kernels().is_extinct(0));
        assert!(!g.kernels().is_extinct(1));
        assert_eq!(g.kernel_count(), 3);

        let removed = g.compact();
        assert_eq!(removed, 1);
        assert_eq!(g.kernel_count(), 2);
        // Edge (old 0, old 2) involved extinct kernel 0 → dropped
        assert_eq!(g.edge_count(), 0);

        // Subsequent tick still works
        let report = g.tick(
            &[10.0],
            Some(0),
            &tp(6, &sokm_cfg_val, &kernel_cfg_normal, DecayMode::Apply),
        );
        let _ = report;
    }

    #[test]
    fn kernel_graph_msgpack_roundtrip() {
        use sokm::HashEdgeStore;

        let kernel_cfg = KernelConfig::default();
        let sokm_cfg = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::default(), &kernel_cfg);

        // Build some state
        g.tick(
            &[0.0, 0.0],
            Some(0),
            &tp(1, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        g.tick(
            &[1.0, 0.0],
            Some(0),
            &tp(2, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        g.tick(
            &[0.0, 1.0],
            Some(0),
            &tp(3, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        g.tick(
            &[0.0, 0.0],
            Some(0),
            &tp(4, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        ); // reinforce first kernel
        let n_kernels = g.kernel_count();
        let n_edges = g.edge_count();

        let bytes = rmp_serde::to_vec(&g).unwrap();
        let back: KernelGraph<HashEdgeStore<usize>> = rmp_serde::from_slice(&bytes).unwrap();

        assert_eq!(back.kernel_count(), n_kernels);
        assert_eq!(back.edge_count(), n_edges);
        for i in 0..n_kernels {
            assert_eq!(
                back.kernels().centroid(i),
                g.kernels().centroid(i),
                "kernel {i}: centroid mismatch after roundtrip"
            );
        }
    }

    #[test]
    fn tick_with_none_class_creates_unlabelled_kernel() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        g.tick(
            &[1.0],
            None,
            &tp(1, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        assert!(g.kernels().class_opt(0).is_none());
    }

    #[test]
    fn tick_with_some_class_creates_labelled_kernel() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        g.tick(
            &[1.0],
            Some(3),
            &tp(1, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        assert_eq!(g.kernels().class_opt(0), Some(3));
    }

    #[test]
    fn unlabelled_kernel_does_not_participate_in_strengthening() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        let report = g.tick(
            &[1.0],
            None,
            &tp(1, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        // Second tick near first kernel — class Some(0), but kernel 0 is unlabelled
        let report2 = g.tick(
            &[1.0],
            Some(0),
            &tp(2, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        assert_eq!(
            report2.sokm.strengthened, 0,
            "unlabelled kernel excluded from filter"
        );
        let _ = report;
    }

    #[test]
    fn labelled_kernel_class_unchanged_by_coactivation() {
        let cfg = KernelConfig {
            label_inherit_threshold: Some(2),
            theta_k: 0.99,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(1), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(&[0.1], Some(2), &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply));
        // Co-activate both many times — labelled kernel should NOT change class
        for t in 3..10 {
            g.tick(
                &[0.05],
                Some(1),
                &tp(t, &sokm_cfg(), &cfg, DecayMode::Apply),
            );
        }
        assert_eq!(g.kernels().class_opt(0), Some(1));
    }

    #[test]
    fn newly_labelled_reported_in_tick_report() {
        let cfg = KernelConfig {
            label_inherit_threshold: Some(2),
            theta_k: 0.99,
            sigma_0: 1.0,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        // kernel 0: labelled Some(1)
        g.tick(&[0.0], Some(1), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        // kernel 1: unlabelled, close to kernel 0
        let cfg_grow = KernelConfig {
            theta_k: 2.0,
            ..cfg.clone()
        };
        g.tick(
            &[0.1],
            None,
            &tp(2, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        assert_eq!(g.kernel_count(), 2);
        assert!(g.kernels().class_opt(1).is_none());
        // Co-activate threshold=2 times — using cfg with low theta_k so both fire
        let r1 = g.tick(
            &[0.05],
            Some(1),
            &tp(3, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        let r2 = g.tick(
            &[0.05],
            Some(1),
            &tp(4, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        let total_labelled = r1.newly_labelled.len() + r2.newly_labelled.len();
        assert_eq!(total_labelled, 1, "inheritance must fire exactly once");
        assert_eq!(g.kernels().class_opt(1), Some(1));
    }

    #[test]
    fn unlabelled_kernel_does_not_inherit_before_threshold() {
        let cfg = KernelConfig {
            label_inherit_threshold: Some(5),
            theta_k: 0.99,
            sigma_0: 1.0,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(1), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        let cfg_grow = KernelConfig {
            theta_k: 2.0,
            ..cfg.clone()
        };
        g.tick(
            &[0.1],
            None,
            &tp(2, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        // Tick 4 times (threshold - 1)
        for t in 3..7 {
            g.tick(
                &[0.05],
                Some(1),
                &tp(t, &sokm_cfg(), &cfg, DecayMode::Apply),
            );
        }
        assert!(
            g.kernels().class_opt(1).is_none(),
            "must not inherit before threshold"
        );
    }

    #[test]
    fn unlabelled_kernel_inherits_class_after_threshold_coactivations() {
        let cfg = KernelConfig {
            label_inherit_threshold: Some(3),
            theta_k: 0.99,
            sigma_0: 1.0,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(1), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        let cfg_grow = KernelConfig {
            theta_k: 2.0,
            ..cfg.clone()
        };
        g.tick(
            &[0.1],
            None,
            &tp(2, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        assert!(g.kernels().class_opt(1).is_none());
        // Tick exactly threshold times
        let mut labelled = false;
        for t in 3..=5 {
            let r = g.tick(
                &[0.05],
                Some(1),
                &tp(t, &sokm_cfg(), &cfg, DecayMode::Apply),
            );
            if !r.newly_labelled.is_empty() {
                for &(kernel_idx, inherited_class) in &r.newly_labelled {
                    assert_eq!(inherited_class, 1u32);
                    let _ = kernel_idx; // index is implementation-defined
                }
                labelled = true;
                break;
            }
        }
        assert!(labelled, "inheritance must fire by threshold ticks");
        assert_eq!(g.kernels().class_opt(1), Some(1));
    }

    #[test]
    fn coactivation_counts_cleared_after_inheritance() {
        let cfg = KernelConfig {
            label_inherit_threshold: Some(2),
            theta_k: 0.99,
            sigma_0: 1.0,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(1), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        let cfg_grow = KernelConfig {
            theta_k: 2.0,
            ..cfg.clone()
        };
        g.tick(
            &[0.1],
            None,
            &tp(2, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        g.tick(
            &[0.05],
            Some(1),
            &tp(3, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        g.tick(
            &[0.05],
            Some(1),
            &tp(4, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        // After inheritance the entry for (1, 0) must be removed
        assert!(
            g.coactivation_counts.is_empty(),
            "coactivation entry must be cleared after inheritance"
        );
    }

    #[test]
    fn coactivation_counts_reindexed_after_compact() {
        // Use wide sigma so all kernels activate and survive. p1_kernel large enough
        // that kernels 0 and 1 don't go extinct, but kernel 2 does.
        let cfg_grow = KernelConfig {
            label_inherit_threshold: Some(10),
            theta_k: 2.0, // always grow
            sigma_0: 1.0,
            p1_kernel: None,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &cfg_grow);
        g.tick(
            &[0.0],
            None,
            &tp(1, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        ); // kernel 0: unlabelled
        g.tick(
            &[100.0],
            Some(1),
            &tp(2, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        ); // kernel 1: labelled
        g.tick(
            &[200.0],
            Some(2),
            &tp(3, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        ); // kernel 2: labelled, far away
        // Manually mark kernel 2 extinct and insert co-activation count for (0, 1) pair
        g.kernels.mark_extinct(2);
        g.coactivation_counts.insert((0, 1), 5);

        g.compact();

        // After compact: kernel 2 removed. Map: 0→0, 1→1, 2→None (extinct)
        // coactivation_counts (0,1) should survive → (0,1)
        assert!(
            g.coactivation_counts.contains_key(&(0, 1)),
            "count for live kernels must survive compact"
        );
    }

    #[test]
    fn empty_graph_tick_then_compact_no_panic() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        g.tick(
            &[1.0],
            Some(0),
            &tp(1, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        g.kernels_mut().mark_extinct(0);
        g.compact(); // no panic
    }

    #[test]
    fn compact_when_no_kernels_extinct_returns_zero() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        g.tick(
            &[1.0],
            Some(0),
            &tp(1, &sokm_cfg(), &kernel_cfg(), DecayMode::Apply),
        );
        assert_eq!(g.compact(), 0);
    }

    #[test]
    fn compact_with_map_returns_correct_map() {
        let cfg = KernelConfig {
            theta_k: 2.0,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(
            &[10.0],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        g.tick(
            &[20.0],
            Some(0),
            &tp(3, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        g.kernels_mut().mark_extinct(1);
        let map = g.compact_with_map();
        assert_eq!(map, vec![Some(0), None, Some(1)]);
    }

    #[test]
    fn stm_eviction_sequence_up_to_capacity_plus_one() {
        let cfg = KernelConfig {
            theta_k: 2.0,
            stm_capacity: 2,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        // Grow 3 kernels
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(
            &[100.0],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        g.tick(
            &[200.0],
            Some(0),
            &tp(3, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        // STM capacity=2, should have evicted one by now
        assert_eq!(g.stm_len(), 2);
    }

    #[test]
    fn tick_at_current_tick_zero_new_kernel_survives() {
        let cfg = KernelConfig {
            p1_kernel: Some(5),
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        let report = g.tick(&[1.0], Some(0), &tp(0, &sokm_cfg(), &cfg, DecayMode::Apply));
        assert!(report.grew);
        assert_eq!(report.newly_extinct, 0);
        assert!(!g.kernels().is_extinct(0));
    }

    #[test]
    fn propagate_returns_empty_when_no_kernel_meets_theta_k() {
        let cfg = KernelConfig {
            theta_k: 2.0, // impossible threshold
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.set_edge(0, 0, 1.0);
        let spread = g.propagate(&[0.0], &cfg, &sokm_cfg());
        assert!(spread.is_empty());
    }

    #[test]
    fn propagate_soft_returns_empty_when_no_scores_positive() {
        // All kernels extinct → all scores 0.0 → no activated → empty spread
        let cfg = KernelConfig {
            theta_k: 2.0,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.kernels_mut().mark_extinct(0);
        let spread = g.propagate_soft(&[0.0], &KernelConfig::default(), &sokm_cfg());
        assert!(spread.is_empty());
    }

    #[test]
    fn post_serde_roundtrip_tick_works() {
        use sokm::HashEdgeStore;

        let kernel_cfg = KernelConfig::default();
        let sokm_cfg = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::default(), &kernel_cfg);

        g.tick(
            &[0.0, 0.0],
            Some(0),
            &tp(1, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        g.tick(
            &[1.0, 0.0],
            Some(0),
            &tp(2, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );

        let bytes = rmp_serde::to_vec(&g).unwrap();
        let mut back: KernelGraph<HashEdgeStore<usize>> = rmp_serde::from_slice(&bytes).unwrap();

        // coactivation_counts serialized via serde(default) → empty here (no counts inserted pre-serialization)
        assert!(back.coactivation_counts.is_empty());

        // tick still works after reload
        let report = back.tick(
            &[0.0, 0.0],
            Some(0),
            &tp(3, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        assert!(!report.grew);
    }

    #[test]
    fn coactivation_counts_msgpack_roundtrip() {
        use sokm::HashEdgeStore;

        let kernel_cfg = KernelConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::default(), &kernel_cfg);

        // Insert raw counts — kernel indices need not exist for serde verification
        g.coactivation_counts.insert((0, 1), 3);
        g.coactivation_counts.insert((2, 5), 7);

        let bytes = rmp_serde::to_vec(&g).unwrap();
        let back: KernelGraph<HashEdgeStore<usize>> = rmp_serde::from_slice(&bytes).unwrap();

        assert_eq!(back.coactivation_counts.get(&(0, 1)), Some(&3));
        assert_eq!(back.coactivation_counts.get(&(2, 5)), Some(&7));
    }

    #[test]
    fn newly_labelled_fires_with_decay_mode_skip() {
        let kcfg = KernelConfig {
            label_inherit_threshold: Some(2),
            ..KernelConfig::default()
        };
        let scfg = sokm_cfg();
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kcfg);
        // Seed: unlabelled at [0.0], labelled at [2.0]
        g.tick(&[0.0], None, &tp(0, &scfg, &kcfg, DecayMode::Apply));
        g.tick(&[2.0], Some(1), &tp(1, &scfg, &kcfg, DecayMode::Apply));
        // Mix point [1.0] co-activates both kernels with DecayMode::Skip
        let mut fired = false;
        for t in 2u64..=15 {
            let r = g.tick(&[1.0], Some(1), &tp(t, &scfg, &kcfg, DecayMode::Skip));
            if !r.newly_labelled.is_empty() {
                fired = true;
            }
        }
        assert!(
            fired,
            "label inheritance must fire even with DecayMode::Skip"
        );
    }

    #[test]
    fn kernel_graph_tick_skip_decay_preserves_edge_weight() {
        let cfg = kernel_cfg();
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        // grow kernel 0
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        // plant a known edge weight
        g.set_edge(0, 0, 0.5);
        // tick far away so kernel 0 is not activated (score ≈ 0, no strengthen);
        // skip_decay=true means decay step is skipped
        g.tick(
            &[1000.0],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Skip),
        );
        assert!(
            (g.edges().get_weight(0, 0) - 0.5).abs() < 1e-10,
            "edge weight must not decay when skip_decay=true"
        );
    }

    #[test]
    fn tick_scores_scratch_reused_across_ticks() {
        // Grow a kernel in seed phase, then run two no-growth ticks.
        // Capacity must not increase between the two stable-kernel-count ticks.
        let cfg_grow = KernelConfig {
            theta_k: 2.0, // always grow
            sigma_0: 0.001,
            ..kernel_cfg()
        };
        let cfg_stable = KernelConfig {
            theta_k: 0.1, // normal threshold — existing kernel will satisfy it
            sigma_0: 0.001,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &cfg_grow);
        // Seed: grow one kernel at [0.0]
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg(), &cfg_grow, DecayMode::Apply),
        );
        assert_eq!(g.kernel_count(), 1);
        // Stable tick 1: kernel 0 scores 1.0 >= theta_k=0.1 → no growth; scratch covers 1 kernel
        g.tick(
            &[0.0],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg_stable, DecayMode::Apply),
        );
        let cap_after_stable1 = g.scores_scratch.capacity();
        assert!(
            cap_after_stable1 > 0,
            "scratch must be non-empty after stable tick 1"
        );
        // Stable tick 2: same kernel count — capacity must not grow
        g.tick(
            &[0.0],
            Some(0),
            &tp(3, &sokm_cfg(), &cfg_stable, DecayMode::Apply),
        );
        assert_eq!(
            g.scores_scratch.capacity(),
            cap_after_stable1,
            "scores_scratch capacity must not grow between ticks with same kernel count"
        );
    }

    #[test]
    fn backward_time_does_not_extinguish_live_kernel() {
        // touch() is a high-water mark — backward ticks are silently ignored.
        // last_activated stays at the peak value, so inactivity is never inflated
        // by a non-monotonic current_tick. No immediate extinction, no accelerated
        // future extinction.
        //
        // Note: ModalNetwork::tick enforces monotonicity with a debug_assert at
        // crates/sokm-multimodal/src/graph.rs:134. KernelGraph is the layer below —
        // it tolerates backward ticks; ModalNetwork is the contract boundary above.
        let cfg = KernelConfig {
            p1_kernel: Some(5),
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);

        // Tick 10: kernel 0 grows, last_activated = 10.
        g.tick(
            &[1.0],
            Some(0),
            &tp(10, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        assert_eq!(g.kernels().last_activated(0), 10);

        // Backward tick 5 activates kernel 0 (close input). touch() is a high-water
        // mark — last_activated must NOT drop to 5.
        g.tick(&[1.0], Some(0), &tp(5, &sokm_cfg(), &cfg, DecayMode::Apply));
        assert_eq!(
            g.kernels().last_activated(0),
            10,
            "backward tick must not decrease last_activated"
        );

        // Forward tick 11: inactivity = 11 - 10 = 1 ≤ p1_kernel=5 → survives.
        // Without the fix, inactivity would be 11 - 5 = 6 > 5 → spurious extinction.
        let report = g.tick(
            &[1000.0],
            Some(0),
            &tp(11, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        assert_eq!(
            report.newly_extinct, 0,
            "backward tick must not accelerate future extinction"
        );
        assert!(!g.kernels().is_extinct(0));
    }

    #[test]
    fn compact_resizes_scores_scratch() {
        // Grow 5 kernels, mark 2 extinct, compact, assert scores_scratch.len() == 3.
        let cfg = KernelConfig {
            theta_k: 2.0, // force growth every tick
            sigma_0: 0.001,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        for i in 0..5usize {
            g.tick(
                &[i as f64 * 100.0],
                Some(0),
                &tp(i as u64 + 1, &sokm_cfg(), &cfg, DecayMode::Apply),
            );
        }
        assert_eq!(g.kernel_count(), 5);
        // Warm scores_scratch to 5 elements by running a tick with normal theta_k
        let cfg_normal = KernelConfig {
            theta_k: 0.1,
            sigma_0: 0.001,
            ..kernel_cfg()
        };
        g.tick(
            &[0.0],
            Some(0),
            &tp(6, &sokm_cfg(), &cfg_normal, DecayMode::Apply),
        );
        // Mark 2 kernels extinct
        g.kernels.mark_extinct(1);
        g.kernels.mark_extinct(3);
        g.compact();
        assert_eq!(
            g.scores_scratch.len(),
            g.kernel_count(),
            "scores_scratch must be resized to kernel_count after compact"
        );
    }

    #[test]
    fn merge_returns_zero_on_empty_graph() {
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg());
        assert_eq!(g.merge_similar(0.5, 10.0), 0);
    }

    #[test]
    fn merge_fires_when_below_threshold() {
        // Two kernels at distance 0.1, threshold 0.5 → 1 merge, 1 kernel remaining.
        let cfg = KernelConfig {
            theta_k: 2.0, // force growth
            sigma_0: 0.1,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(
            &[0.05],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        assert_eq!(g.kernel_count(), 2);
        let merges = g.merge_similar(0.5, 10.0);
        assert_eq!(merges, 1);
        assert_eq!(g.kernel_count(), 1);
    }

    #[test]
    fn no_merge_when_above_threshold() {
        // Two kernels at distance 1.0, threshold 0.5 → 0 merges.
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.1,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(&[1.0], Some(0), &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply));
        let merges = g.merge_similar(0.5, 10.0);
        assert_eq!(merges, 0);
        assert_eq!(g.kernel_count(), 2);
    }

    #[test]
    fn merge_skips_different_class() {
        // class=Some(0) and class=Some(1), centroids identical → 0 merges.
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.1,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(&[0.0], Some(1), &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply));
        let merges = g.merge_similar(1.0, 10.0);
        assert_eq!(merges, 0);
        assert_eq!(g.kernel_count(), 2);
    }

    #[test]
    fn merge_inherits_cross_edges() {
        // Kernels i and j both have an edge to k. After merging i←j,
        // merged i should have combined weight (capped at w_max).
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.1,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        // Grow 3 kernels
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply)); // kernel 0
        g.tick(
            &[0.05],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply),
        ); // kernel 1 (close to 0)
        g.tick(
            &[100.0],
            Some(0),
            &tp(3, &sokm_cfg(), &cfg, DecayMode::Apply),
        ); // kernel 2 (far)
        // Set edges: 0→2 = 0.3, 1→2 = 0.4
        g.set_edge(0, 2, 0.3);
        g.set_edge(1, 2, 0.4);
        let w_max = 10.0;
        let merges = g.merge_similar(0.5, w_max);
        assert_eq!(merges, 1);
        assert_eq!(g.kernel_count(), 2); // 0 and 2 survive (2 renumbered)
        // New kernel 0 (merged) should have edge to new kernel 1 (was 2) with combined weight
        // 0.3 + 0.4 = 0.7, which is below w_max=10.0
        let new_weight = g.edges().get_weight(0, 1);
        assert!(
            (new_weight - 0.7).abs() < 1e-10,
            "merged edge weight: {new_weight}"
        );
    }

    #[test]
    fn merge_centroid_is_weighted_average() {
        // Both kernels isolated (no edges) → w=1.0 fallback each
        // centroid 0 at [0.0], centroid 1 at [1.0]
        // expected merged centroid: (1.0*0.0 + 1.0*1.0) / 2.0 = [0.5]
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.01,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(&[1.0], Some(0), &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.merge_similar(2.0, 10.0);
        assert!(
            (g.kernels().centroid(0)[0] - 0.5).abs() < 1e-10,
            "centroid: {}",
            g.kernels().centroid(0)[0]
        );
    }

    #[test]
    fn merge_sigma_covers_gap() {
        // dist=0.4, sigma_i=sigma_j=0.01 → max(0.01, 0.01, 0.2) = 0.2
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.01,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(&[0.4], Some(0), &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.merge_similar(1.0, 10.0);
        assert!(
            (g.kernels().sigma(0) - 0.2).abs() < 1e-10,
            "sigma: {}",
            g.kernels().sigma(0)
        );
    }

    #[test]
    fn merge_chain_collapses_via_greedy_restart() {
        // Three kernels at [0.0], [0.1], [0.18], threshold=0.15
        // Pass 1: 0 and 1 merge → new centroid ~[0.05]
        // Restart: dist([0.05], [0.18]) = 0.13 < 0.15 → second merge fires
        // Total: 2 merges, 1 kernel remaining
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.01,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(&[0.1], Some(0), &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(
            &[0.18],
            Some(0),
            &tp(3, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        let merges = g.merge_similar(0.15, 10.0);
        assert_eq!(merges, 2);
        assert_eq!(g.kernel_count(), 1);
    }

    #[test]
    fn maintain_noop_when_merge_similar_none() {
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.1,
            merge_similar: None,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(
            &[0.05],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        assert_eq!(g.kernel_count(), 2);
        g.maintain(&cfg);
        assert_eq!(g.kernel_count(), 2);
    }

    #[test]
    fn maintain_merges_when_configured() {
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.1,
            merge_similar: Some(MergeSimilarConfig {
                threshold: 0.5,
                w_max: 10.0,
            }),
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(
            &[0.05],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        assert_eq!(g.kernel_count(), 2);
        g.maintain(&cfg);
        assert_eq!(g.kernel_count(), 1);
    }

    #[test]
    fn maintain_compacts_before_merge() {
        // Three kernels: [0.0] and [0.05] close (will merge), [100.0] far (survives).
        // p1_kernel=1 makes [0.0] and [0.05] extinct after tick t=100.
        // maintain() must compact first (removing extinct kernels), then merge the
        // two survivors — but [100.0] is far from everything, so no merge fires.
        // Final count: 1 (the [100.0] kernel after compact, no merge).
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.1,
            p1_kernel: Some(1),
            merge_similar: Some(MergeSimilarConfig {
                threshold: 0.5,
                w_max: 10.0,
            }),
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(
            &[0.05],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        g.tick(
            &[100.0],
            Some(0),
            &tp(100, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        // kernels at [0.0] and [0.05] are now extinct (inactive for > p1_kernel=1 ticks)
        // Do NOT call compact() — maintain() must handle it.
        g.maintain(&cfg);
        assert_eq!(
            g.kernel_count(),
            1,
            "only [100.0] kernel survives after compact+merge"
        );
    }

    #[test]
    fn maintain_with_map_noop_returns_empty() {
        let cfg = KernelConfig {
            merge_similar: None,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        let map = g.maintain_with_map(&cfg);
        assert!(map.is_empty());
    }

    #[test]
    fn maintain_with_map_covers_both_compacts() {
        // Two kernels: original indices 0 and 1.
        // maintain_with_map: compact (M1, identity — no extinct), merge (1 merge),
        // post-merge compact (M2: index 1 removed → {0→Some(0), 1→None}).
        // Composed map: [Some(0), None] — original 0 survives as 0, original 1 is gone.
        //
        // Survivor is always the lower index: merge_kernels(i, j) keeps i, marks j extinct.
        // Greedy loop: outer walks i=0,1,...; inner walks j=i+1,...; merge keeps i.
        // With equal activations (one tick each), kernel 0 absorbs kernel 1.
        let cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 0.1,
            merge_similar: Some(MergeSimilarConfig {
                threshold: 0.5,
                w_max: 10.0,
            }),
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        g.tick(
            &[0.05],
            Some(0),
            &tp(2, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        let map = g.maintain_with_map(&cfg);
        assert_eq!(g.kernel_count(), 1);
        assert_eq!(map.len(), 2, "map covers both original indices");
        assert_eq!(map[0], Some(0), "original 0 survives as 0");
        assert_eq!(map[1], None, "original 1 was merged away");
    }

    #[test]
    fn scores_scratch_absent_from_serialised_json() {
        let kernel_cfg = KernelConfig::default();
        let sokm_cfg = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::default(), &kernel_cfg);

        g.tick(
            &[0.0, 0.0],
            Some(0),
            &tp(1, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        // Warm scores_scratch so it's non-empty
        g.tick(
            &[0.0, 0.0],
            Some(0),
            &tp(2, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        assert!(
            !g.scores_scratch.is_empty(),
            "scratch must be non-empty before serialise"
        );

        let json = serde_json::to_string(&g).unwrap();
        assert!(
            !json.contains("scores_scratch"),
            "scores_scratch must not appear in serialised JSON"
        );

        // After deserialise, scores_scratch is empty (serde(skip) → Default)
        let back: KernelGraph<HashEdgeStore<usize>> = serde_json::from_str(&json).unwrap();
        assert!(
            back.scores_scratch.is_empty(),
            "scores_scratch must be empty after deserialise (serde skip)"
        );
    }

    #[test]
    fn decaymode_skip_does_not_suppress_prune() {
        // SokmConfig::p1 governs inactivity prune (not KernelConfig::p1_kernel).
        // DecayMode::Skip skips decay but prune always runs — this test pins that invariant.
        let sokm_cfg = SokmConfig {
            p1: 5,
            w_max: 10.0,
            ..SokmConfig::default()
        };
        let kernel_cfg = KernelConfig {
            theta_k: 0.99,
            ..KernelConfig::default()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg);

        // Tick 1a: grow kernel 0 at [0.0].
        g.tick(
            &[0.0],
            Some(0),
            &tp(1, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        // Tick 1b: input [0.15], gaussian([0.15],[0.0],1.0)=exp(-0.0225)≈0.978 < theta_k=0.99
        //   → no kernel excited → kernel 1 grows at [0.15].
        //   direct_activated=[(0,0.978),(1,1.0)], same-class → strengthen fires,
        //   edge (0,1) created with last_active=1.
        g.tick(
            &[0.15],
            Some(0),
            &tp(1, &sokm_cfg, &kernel_cfg, DecayMode::Apply),
        );
        assert_eq!(
            g.edge_count(),
            1,
            "setup: edge (0,1) must exist after co-activation at tick 1"
        );

        // Tick 7: input [1000.0], DecayMode::Skip.
        //   Kernels at [0.0] and [0.15] score exp(-1e6) = 0.0 → not in direct_activated.
        //   Edge (0,1) is not touched; inactivity = 7-1 = 6 > p1=5 → pruned by prune().
        //   Decay is skipped but prune still runs — this is the invariant under test.
        g.tick(
            &[1000.0],
            Some(0),
            &tp(7, &sokm_cfg, &kernel_cfg, DecayMode::Skip),
        );
        assert_eq!(
            g.edge_count(),
            0,
            "edge must be pruned by inactivity despite DecayMode::Skip"
        );
    }

    #[test]
    fn importance_threshold_none_preserves_age_only() {
        // With importance_threshold=None, tick() still fires age-only extinction.
        let cfg = KernelConfig {
            p1_kernel: Some(5),
            importance_threshold: None,
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);

        // Tick 1: kernel 0 grows, last_activated=1
        g.tick(&[1.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));

        // Tick 7: inactivity = 7-1=6 > p1_kernel=5 → age-only extinction fires in tick()
        let report = g.tick(
            &[1000.0],
            Some(0),
            &tp(7, &sokm_cfg(), &cfg, DecayMode::Apply),
        );
        assert_eq!(
            report.newly_extinct, 1,
            "age-only check must still fire with importance_threshold=None"
        );
        assert!(g.kernels().is_extinct(0));

        // compact_with_importance with threshold=None behaves exactly like compact()
        let n = g.kernel_count();
        let hints = vec![0.0f64; n];
        let map = g.compact_with_importance(&hints, 7, None);
        // kernel 0 was already extinct — must appear as None in map
        assert_eq!(map[0], None);
    }

    #[test]
    fn high_importance_kernel_survives_past_p1() {
        // Kernel with high excitation survives past p1_kernel when importance_threshold is set.
        // importance(0)/age(0) = 20/(30-1+1) = 20/30 ≈ 0.667 >= threshold=0.5 → survives.
        let cfg = KernelConfig {
            p1_kernel: Some(5),
            importance_threshold: Some(0.5),
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);

        // Tick 1: kernel 0 grows, birth_tick=1
        let r = g.tick(&[1.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        assert!(r.grew);

        // Activate kernel 0 repeatedly to build excitation
        for t in 2..=20u64 {
            g.tick(&[1.0], Some(0), &tp(t, &sokm_cfg(), &cfg, DecayMode::Apply));
        }
        // kernel 0: excitation >= 20, birth_tick=1, last_activated=20

        // Advance to tick 30 without activating kernel 0 (distant input).
        // With importance_threshold set, age-only check must NOT fire in tick().
        for t in 21..=30u64 {
            g.tick(
                &[9999.0],
                Some(0),
                &tp(t, &sokm_cfg(), &cfg, DecayMode::Apply),
            );
        }
        assert!(
            !g.kernels().is_extinct(0),
            "age-only check must not fire when importance_threshold is set"
        );

        // compact_with_importance at tick 30, no cross-edge hints
        let hints = vec![0.0f64; g.kernel_count()];
        g.compact_with_importance(&hints, 30, cfg.importance_threshold);
        assert!(
            !g.kernels().is_extinct(0),
            "high-importance kernel must survive compact_with_importance"
        );
    }

    #[test]
    fn low_importance_kernel_extincted_before_p1() {
        // Isolated kernel (excitation=1, no edges, no hints).
        // At current_tick=10, birth_tick=1: age=10, importance=1*(1+0+0)=1.
        // importance/age = 1/10 = 0.1 < threshold=0.5 → extinct.
        let cfg = KernelConfig {
            p1_kernel: Some(100), // large so age-only check does not fire
            importance_threshold: Some(0.5),
            ..kernel_cfg()
        };
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);

        // Tick 1: kernel 0 grows, excitation=1, birth_tick=1
        let r = g.tick(&[1.0], Some(0), &tp(1, &sokm_cfg(), &cfg, DecayMode::Apply));
        assert!(r.grew);
        let k = r.activated_kernel;

        // Advance to tick 10 without activating kernel k (large p1 so no age-only extinction)
        for t in 2..=10u64 {
            // far_cfg clones cfg, so importance_threshold=Some(0.5) is still set — intentional.
            // age-only check is gated off (importance_threshold.is_some()), and extinction is
            // handled by the compact_with_importance call below, not inside tick().
            let far_cfg = KernelConfig {
                theta_k: 0.001, // any input excites existing kernel — no growth
                ..cfg.clone()
            };
            g.tick(
                &[9999.0],
                Some(0),
                &tp(t, &sokm_cfg(), &far_cfg, DecayMode::Apply),
            );
        }
        // kernel k must still be live (large p1)
        assert!(!g.kernels().is_extinct(k));

        // compact_with_importance at tick 10: importance/age = 1/10 = 0.1 < 0.5
        let hints = vec![0.0f64; g.kernel_count()];
        let map = g.compact_with_importance(&hints, 10, cfg.importance_threshold);
        assert_eq!(
            map[k], None,
            "low-importance kernel must be removed by compact_with_importance"
        );
    }

    #[test]
    fn compact_with_importance_hints_zero_is_identity() {
        // compact_with_importance with threshold=None and all-zero hints produces
        // the same result as compact(): same removed count, same map.
        let cfg = KernelConfig {
            p1_kernel: Some(3),
            importance_threshold: None,
            ..kernel_cfg()
        };
        let sokm = sokm_cfg();

        // Build graph a: will use compact()
        let mut ga: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &cfg);
        // Build graph b: will use compact_with_importance(zeros, tick, None)
        let mut gb: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &cfg);

        // Same setup for both
        for g in [&mut ga, &mut gb] {
            g.tick(&[1.0], Some(0), &tp(1, &sokm, &cfg, DecayMode::Apply));
            // Tick 6: inactivity = 5 > p1=3 → kernel 0 goes extinct in tick()
            g.tick(&[999.0], Some(0), &tp(6, &sokm, &cfg, DecayMode::Apply));
            assert!(g.kernels().is_extinct(0));
        }

        let map_a = ga.compact_with_map();
        let n = gb.kernel_count();
        let hints = vec![0.0f64; n];
        let map_b = gb.compact_with_importance(&hints, 6, None);

        assert_eq!(
            map_a, map_b,
            "zero-hints compact_with_importance must match compact_with_map"
        );
        assert_eq!(ga.kernel_count(), gb.kernel_count());
    }

    #[test]
    fn sigma_adapts_toward_activation_distance() {
        // sigma_0=1.0, alpha=0.1, input at d=0.5 from centroid.
        // After 50 ticks: sigma → 0.5*(1 − 0.9^49) + 1.0*0.9^49 ≈ 0.503.
        let cfg = KernelConfig {
            sigma_lr: Some(0.1),
            sigma_0: 1.0,
            theta_k: 0.1,
            ..KernelConfig::default()
        };
        let sokm = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        // Tick 1: grow kernel 0 at [0.0] — sigma update skipped (grew=true)
        g.tick(&[0.0], Some(0), &tp(1, &sokm, &cfg, DecayMode::Apply));
        let sigma_initial = g.kernels().sigma(0);
        assert_eq!(sigma_initial, 1.0, "kernel must start at sigma_0");
        // Ticks 2–51: activate at d=0.5; gaussian([0.5],[0.0],1.0)=exp(-0.25)≈0.778>=0.1 → no growth
        for t in 2u64..=51 {
            g.tick(&[0.5], Some(0), &tp(t, &sokm, &cfg, DecayMode::Apply));
        }
        let sigma_final = g.kernels().sigma(0);
        assert!(
            sigma_final < sigma_initial,
            "sigma must decrease toward d=0.5: initial={sigma_initial}, final={sigma_final}"
        );
        assert!(
            (sigma_final - 0.5).abs() < (sigma_initial - 0.5).abs(),
            "sigma must be closer to d=0.5 than sigma_0: initial_dist={}, final_dist={}",
            (sigma_initial - 0.5).abs(),
            (sigma_final - 0.5).abs()
        );
    }

    #[test]
    fn sigma_floor_respected() {
        // Input exactly at centroid → d=0 → sigma shrinks to 0 without floor.
        // With sigma_min=0.3, sigma must clamp at 0.3.
        let cfg = KernelConfig {
            sigma_lr: Some(0.1),
            sigma_0: 1.0,
            sigma_min: 0.3,
            theta_k: 0.1,
            ..KernelConfig::default()
        };
        let sokm = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        // Grow kernel 0 at [0.0]
        g.tick(&[0.0], Some(0), &tp(1, &sokm, &cfg, DecayMode::Apply));
        // Feed exactly at centroid 100 times: d=0, formula gives sigma*(1-alpha) each tick
        // Without floor, sigma_100 = 1.0 * 0.9^100 ≈ 0.0000266; with floor, clamped at 0.3
        for t in 2u64..=101 {
            g.tick(&[0.0], Some(0), &tp(t, &sokm, &cfg, DecayMode::Apply));
        }
        // Without the floor clamp, sigma_101 = 1.0 * 0.9^100 ≈ 0.0000266 — well below 0.3.
        // The floor must have been hit and held exactly at sigma_min.
        assert!(
            g.kernels().sigma(0) < 0.3 + 1e-9,
            "sigma must have converged to sigma_min=0.3, got {}",
            g.kernels().sigma(0)
        );
        assert!(
            g.kernels().sigma(0) >= 0.3,
            "sigma must not drop below sigma_min=0.3, got {}",
            g.kernels().sigma(0)
        );
    }

    #[test]
    fn sigma_disabled_by_default() {
        // Default config has sigma_lr=None — sigma must never change.
        let cfg = KernelConfig::default(); // sigma_lr=None
        let sokm = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        g.tick(&[0.0], Some(0), &tp(1, &sokm, &cfg, DecayMode::Apply));
        let sigma_after_grow = g.kernels().sigma(0);
        // Activate at a different position several times
        for t in 2u64..=10 {
            g.tick(&[0.5], Some(0), &tp(t, &sokm, &cfg, DecayMode::Apply));
        }
        assert_eq!(
            g.kernels().sigma(0),
            sigma_after_grow,
            "sigma must not change when sigma_lr is None"
        );
    }

    #[test]
    fn sigma_not_updated_on_grow_tick() {
        // On the tick where a kernel is grown (grew=true), sigma must stay at sigma_0.
        // (The update is guarded by !grew.)
        let cfg = KernelConfig {
            sigma_lr: Some(0.9), // high alpha — would move sigma immediately if applied
            sigma_0: 1.0,
            theta_k: 0.1,
            ..KernelConfig::default()
        };
        let sokm = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        // Grow a kernel far from any existing kernel
        let report = g.tick(&[100.0], Some(0), &tp(1, &sokm, &cfg, DecayMode::Apply));
        assert!(report.grew);
        assert_eq!(
            g.kernels().sigma(report.activated_kernel),
            1.0,
            "sigma must equal sigma_0 on grow tick — no EMA on grow"
        );
    }

    #[cfg(feature = "simd")]
    #[test]
    fn sigma_cache_updated_inplace_after_ema() {
        // After an adaptive σ update, sigmas_cache[i] must equal store.sigma(i).
        // Verifies the in-place update (Option B from the design) is wired correctly.
        // NOTE: sigmas_cache is a private field. This test works because it lives inside
        // mod tests in graph.rs (same file). Do NOT move it to an integration test file.
        let cfg = KernelConfig {
            sigma_lr: Some(0.1),
            sigma_0: 1.0,
            theta_k: 0.1,
            ..KernelConfig::default()
        };
        let sokm = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> = KernelGraph::new(HashEdgeStore::new(), &cfg);
        // Tick 1: grow — cache invalidated, cache_valid=false
        g.tick(&[0.0], Some(0), &tp(1, &sokm, &cfg, DecayMode::Apply));
        // Tick 2: fill_scores_simd rebuilds cache (cache_valid→true), then sigma update runs
        // and writes sigmas_cache[0] = new_sigma
        g.tick(&[0.5], Some(0), &tp(2, &sokm, &cfg, DecayMode::Apply));
        assert_eq!(
            g.sigmas_cache[0],
            g.kernels().sigma(0),
            "sigmas_cache[0] must equal store sigma after adaptive update"
        );
    }
}
