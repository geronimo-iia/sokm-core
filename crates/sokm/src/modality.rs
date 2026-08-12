/// Metadata for a single modality tick. Does not own or borrow the input vector.
///
/// `x: &[f64]` is passed as a separate parameter to `Modality::tick`, not embedded
/// here. Keeping `x` separate avoids a lifetime parameter on `ModalInput` propagating
/// through every trait method signature and call site.
#[derive(Debug, Clone)]
pub struct ModalInput {
    pub class: Option<u32>,
    pub event_time: u64,
}

/// Output from a single modality tick.
///
/// Does not carry a dense score vector — cross-strengthen uses `activated` (sparse),
/// and recall calls `score()` directly (pure, no tick). At 10k kernels a dense
/// `Vec<f64>` per tick with no consumer is pure waste.
///
/// # Example
///
/// ```rust
/// use sokm::ModalityReport;
/// let r = ModalityReport::new(vec![], false, 0, vec![], 0);
/// assert!(r.newly_labelled.is_empty());
/// ```
#[derive(Debug, Clone)]
pub struct ModalityReport {
    /// Activated kernels with their class labels. Sparse — score > 0.0 only.
    pub activated: Vec<(usize, Option<u32>)>,
    pub grew: bool,
    pub newly_extinct: usize,
    /// Kernels that inherited a class label this tick via label inheritance. `(kernel_idx, class)`.
    pub newly_labelled: Vec<(usize, u32)>,
    /// Echoed from `ModalInput.event_time`. Self-contained record for the composition layer.
    pub event_time: u64,
}

impl ModalityReport {
    pub fn new(
        activated: Vec<(usize, Option<u32>)>,
        grew: bool,
        newly_extinct: usize,
        newly_labelled: Vec<(usize, u32)>,
        event_time: u64,
    ) -> Self {
        Self {
            activated,
            grew,
            newly_extinct,
            newly_labelled,
            event_time,
        }
    }
}

/// Minimal behavioral contract for a modality in a multi-modality system.
///
/// Implementors own their config, edge store, and kernel store.
/// The composition layer sees only this surface.
///
/// # Object safety
/// This trait is object-safe. No generic parameters, no `Self` return types.
pub trait Modality: Send + Sync {
    /// Pure scoring — no side effects.
    ///
    /// Returns `(kernel_idx, score)` for all kernels with score > 0.0.
    /// Must not mutate any state.
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)>;

    /// Advance one tick.
    ///
    /// `x` is the input vector. `input` carries tick metadata (class, event time).
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport;

    /// Compact extinct kernels.
    ///
    /// Returns the old→new index map. Must only be called between ticks.
    fn compact(&mut self) -> Vec<Option<usize>>;

    /// Compact with per-kernel importance hints from external sources.
    ///
    /// `hints[i]` is the cross-modal edge weight sum for kernel `i` — added to the
    /// intra-modal importance score before the extinction threshold check.
    /// `current_tick` is used to compute kernel age.
    ///
    /// Default impl ignores hints and delegates to `compact()`.
    fn compact_with_importance(
        &mut self,
        hints: &[f64],
        current_tick: u64,
    ) -> Vec<Option<usize>> {
        let _ = hints;
        let _ = current_tick;
        self.compact()
    }

    /// Run a maintenance pass: compact extinct kernels, then merge redundant ones if configured.
    ///
    /// Returns the old→new index map (same contract as `compact`). Returns an empty vec
    /// when no structural change occurred (i.e. `merge_similar` is `None` in config).
    ///
    /// Must only be called between ticks. Scheduling is the caller's responsibility.
    fn maintain(&mut self) -> Vec<Option<usize>>;

    /// Current kernel count (including extinct, before compact).
    fn kernel_count(&self) -> usize;

    /// Class label for kernel `i`. `None` if unlabelled.
    ///
    /// Allows the composition layer to interpret recall results without
    /// downcasting — `score()` returns kernel indices but no class labels.
    fn kernel_class(&self, i: usize) -> Option<u32>;
}
