use sokm::{DecayMode, EdgeStore, ModalInput, Modality, ModalityReport, Reindex};
use sokm_kernel::KernelStore;

use crate::graph::EmotionalKernelGraph;
use crate::policy::GlobalEmotionPolicy;

impl<S, K, P> Modality for EmotionalKernelGraph<S, K, P>
where
    S: EdgeStore<usize> + Reindex + Send + Sync,
    K: KernelStore + Send + Sync,
    P: GlobalEmotionPolicy,
{
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)> {
        sokm_kernel::compute_scores(self.graph.kernels(), x, &self.cfg.kernel)
            .into_iter()
            .enumerate()
            .filter(|(_, s)| *s > 0.0)
            .collect()
    }

    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let e_target = [self.cfg.emotion.optimal.e1, self.cfg.emotion.optimal.e2];
        let report = self.tick(x, input.class, e_target, input.event_time, DecayMode::Apply);
        let activated = report
            .kernel
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, s)| *s > 0.0)
            .map(|(i, _)| (i, self.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport::new(
            activated,
            report.kernel.grew,
            report.kernel.newly_extinct,
            report.kernel.newly_labelled,
            input.event_time,
        )
    }

    fn compact(&mut self) -> Vec<Option<usize>> {
        self.compact_with_map()
    }

    fn maintain(&mut self) -> Vec<Option<usize>> {
        self.graph.maintain_with_map(&self.cfg.kernel)
    }

    fn kernel_count(&self) -> usize {
        self.kernel_count()
    }

    fn kernel_class(&self, i: usize) -> Option<u32> {
        self.graph.kernels().class_opt(i)
    }
}

/// Adapter that wraps `EmotionalKernelGraph` with a mutable `e_target`.
///
/// `EmotionalKernelGraph::tick` takes `e_target` at call time — correct for a
/// low-level primitive where the caller varies the target across training phases
/// (Hoya Phase 3 self-evolution, Phase 4/5 attentive gating). At the `Modality`
/// boundary the target must be stored. The caller updates `e_target` at phase
/// transitions; `Modality::tick` reads it from `self`.
pub struct EmotionalConfiguredModality<S, K, P>
where
    S: EdgeStore<usize> + Reindex,
    K: KernelStore,
    P: GlobalEmotionPolicy,
{
    pub graph: EmotionalKernelGraph<S, K, P>,
    /// Current emotional target. Updated by the caller at phase transitions.
    pub e_target: [f64; 2],
}

impl<S, K, P> EmotionalConfiguredModality<S, K, P>
where
    S: EdgeStore<usize> + Reindex,
    K: KernelStore,
    P: GlobalEmotionPolicy,
{
    pub fn new(graph: EmotionalKernelGraph<S, K, P>, e_target: [f64; 2]) -> Self {
        Self { graph, e_target }
    }
}

impl<S, K, P> Modality for EmotionalConfiguredModality<S, K, P>
where
    S: EdgeStore<usize> + Reindex + Send + Sync,
    K: KernelStore + Send + Sync,
    P: GlobalEmotionPolicy,
{
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)> {
        self.graph.score(x)
    }

    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self.graph.tick(
            x,
            input.class,
            self.e_target,
            input.event_time,
            DecayMode::Apply,
        );
        let activated = report
            .kernel
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, s)| *s > 0.0)
            .map(|(i, _)| (i, self.graph.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport::new(
            activated,
            report.kernel.grew,
            report.kernel.newly_extinct,
            report.kernel.newly_labelled,
            input.event_time,
        )
    }

    fn compact(&mut self) -> Vec<Option<usize>> {
        self.graph.compact_with_map()
    }

    fn maintain(&mut self) -> Vec<Option<usize>> {
        self.graph.graph.maintain_with_map(&self.graph.cfg.kernel)
    }

    fn kernel_count(&self) -> usize {
        self.graph.kernel_count()
    }

    fn kernel_class(&self, i: usize) -> Option<u32> {
        self.graph.graph.kernels().class_opt(i)
    }
}
