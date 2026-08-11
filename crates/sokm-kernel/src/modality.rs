use sokm::{DecayMode, EdgeStore, ModalInput, Modality, ModalityReport, Reindex, SokmConfig};

use crate::{KernelConfig, KernelGraph, KernelStore, KernelTickParams, compute_scores};

/// Adapter that wraps `KernelGraph` with stored config, implementing `Modality`.
///
/// `KernelGraph::tick` takes config at call time — correct for a low-level primitive.
/// At the `Modality` boundary each implementor owns its config. `ConfiguredModality`
/// bridges the two without modifying `KernelGraph`.
pub struct ConfiguredModality<S, K = crate::store::DefaultKernelStore>
where
    S: EdgeStore<usize> + Reindex,
    K: KernelStore,
{
    pub graph: KernelGraph<S, K>,
    pub sokm_cfg: SokmConfig,
    pub kernel_cfg: KernelConfig,
}

impl<S, K> ConfiguredModality<S, K>
where
    S: EdgeStore<usize> + Reindex,
    K: KernelStore + Default,
{
    pub fn new(edges: S, sokm_cfg: SokmConfig, kernel_cfg: KernelConfig) -> Self {
        Self {
            graph: KernelGraph::new(edges, &kernel_cfg),
            sokm_cfg,
            kernel_cfg,
        }
    }
}

impl<S, K> Modality for ConfiguredModality<S, K>
where
    S: EdgeStore<usize> + Reindex + Send + Sync,
    K: KernelStore + Send + Sync,
{
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)> {
        compute_scores(self.graph.kernels(), x, &self.kernel_cfg)
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .collect()
    }

    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let params = KernelTickParams {
            current_tick: input.event_time,
            sokm_cfg: &self.sokm_cfg,
            kernel_cfg: &self.kernel_cfg,
            decay: DecayMode::Apply,
        };
        let report = self.graph.tick(x, input.class, &params);
        let activated = report
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport::new(
            activated,
            report.grew,
            report.newly_extinct,
            report.newly_labelled,
            input.event_time,
        )
    }

    fn compact(&mut self) -> Vec<Option<usize>> {
        self.graph.compact_with_map()
    }

    fn kernel_count(&self) -> usize {
        self.graph.kernel_count()
    }

    fn kernel_class(&self, i: usize) -> Option<u32> {
        self.graph.kernels().class_opt(i)
    }
}
