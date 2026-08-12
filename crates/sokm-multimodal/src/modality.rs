use sokm::{DecayMode, EdgeStore, ModalInput, Modality, ModalityReport, Reindex};
use sokm_kernel::{DefaultKernelStore, KernelStore};

use crate::config::GestaltConfig;
use crate::graph::GestaltKernelGraph;

/// Adapter that wraps `GestaltKernelGraph` with stored config, implementing `Modality`.
///
/// `GestaltKernelGraph::tick` takes config at call time — correct for a low-level primitive.
/// At the `Modality` boundary each implementor owns its config. `ConfiguredGestaltModality`
/// bridges the two without modifying `GestaltKernelGraph`.
pub struct ConfiguredGestaltModality<S1, S2, K1 = DefaultKernelStore, K2 = DefaultKernelStore>
where
    S1: EdgeStore<usize> + Reindex,
    S2: EdgeStore<usize> + Reindex,
    K1: KernelStore,
    K2: KernelStore,
{
    pub graph: GestaltKernelGraph<S1, S2, K1, K2>,
    pub cfg: GestaltConfig,
}

impl<S1, S2, K1, K2> ConfiguredGestaltModality<S1, S2, K1, K2>
where
    S1: EdgeStore<usize> + Reindex,
    S2: EdgeStore<usize> + Reindex,
    K1: KernelStore + Default,
    K2: KernelStore + Default,
{
    pub fn new(edges1: S1, edges2: S2, dim1: usize, dim2: usize, cfg: GestaltConfig) -> Self {
        Self {
            graph: GestaltKernelGraph::new(edges1, edges2, dim1, dim2, &cfg),
            cfg,
        }
    }
}

impl<S1, S2, K1, K2> Modality for ConfiguredGestaltModality<S1, S2, K1, K2>
where
    S1: EdgeStore<usize> + Reindex + Send + Sync,
    S2: EdgeStore<usize> + Reindex + Send + Sync,
    K1: KernelStore + Send + Sync,
    K2: KernelStore + Send + Sync,
{
    fn score(&self, x: &[f64]) -> Vec<(usize, f64)> {
        self.graph.score(x, &self.cfg.kernel)
    }

    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self.graph.tick(
            x,
            input.class,
            input.event_time,
            &self.cfg,
            DecayMode::Apply,
        );
        let offset = self.graph.kernel_count_modal1();
        let mut activated: Vec<(usize, Option<u32>)> = report
            .modal1
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.graph.modal1().kernels().class_opt(i)))
            .collect();
        activated.extend(
            report
                .modal2
                .scores
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s > 0.0)
                .map(|(i, _)| (i + offset, self.graph.modal2().kernels().class_opt(i))),
        );
        let mut newly_labelled = report.modal1.newly_labelled;
        newly_labelled.extend(
            report
                .modal2
                .newly_labelled
                .iter()
                .map(|&(idx, class)| (idx + offset, class)),
        );
        ModalityReport::new(
            activated,
            report.modal1.grew || report.modal2.grew,
            report.modal1.newly_extinct + report.modal2.newly_extinct,
            newly_labelled,
            input.event_time,
        )
    }

    fn compact(&mut self) -> Vec<Option<usize>> {
        let n1 = self.graph.kernel_count_modal1();
        let n2 = self.graph.kernel_count_modal2();
        let (map1, map2) = self.graph.compact_with_map();
        let new_n1 = self.graph.kernel_count_modal1();
        let mut merged = Vec::with_capacity(n1 + n2);
        merged.extend_from_slice(&map1);
        merged.extend(map2.iter().map(|m| m.map(|i| i + new_n1)));
        merged
    }

    fn maintain(&mut self) -> Vec<Option<usize>> {
        if self.cfg.kernel.merge_similar.is_none() {
            return Vec::new();
        }
        let n1 = self.graph.kernel_count_modal1();
        let n2 = self.graph.kernel_count_modal2();
        let (map1, map2) = self.graph.maintain_with_map(&self.cfg);
        let new_n1 = self.graph.kernel_count_modal1();
        let mut merged = Vec::with_capacity(n1 + n2);
        merged.extend_from_slice(&map1);
        merged.extend(map2.iter().map(|m| m.map(|i| i + new_n1)));
        merged
    }

    fn kernel_count(&self) -> usize {
        self.graph.kernel_count_modal1() + self.graph.kernel_count_modal2()
    }

    fn kernel_class(&self, i: usize) -> Option<u32> {
        self.graph.kernel_class(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sokm::HashEdgeStore;

    fn make() -> ConfiguredGestaltModality<HashEdgeStore<usize>, HashEdgeStore<usize>> {
        ConfiguredGestaltModality::new(
            HashEdgeStore::new(),
            HashEdgeStore::new(),
            2,
            2,
            GestaltConfig::default(),
        )
    }

    #[test]
    fn tick_grows_both_modalities() {
        let mut m = make();
        m.tick(
            &[1.0, 0.0, 0.0, 1.0],
            &ModalInput {
                class: Some(1),
                event_time: 0,
            },
        );
        assert!(m.kernel_count() > 0);
    }

    #[test]
    fn score_returns_nonempty_after_tick() {
        let mut m = make();
        m.tick(
            &[1.0, 0.0, 0.0, 1.0],
            &ModalInput {
                class: Some(1),
                event_time: 0,
            },
        );
        let scores = m.score(&[1.0, 0.0, 0.0, 1.0]);
        assert!(!scores.is_empty());
    }

    #[test]
    fn compact_returns_map() {
        let mut m = make();
        for t in 0..3u64 {
            m.tick(
                &[1.0, 0.0, 0.0, 1.0],
                &ModalInput {
                    class: Some(1),
                    event_time: t,
                },
            );
        }
        let map = m.compact();
        assert_eq!(map.len(), m.kernel_count());
    }

    #[test]
    fn gestalt_maintain_noop_returns_empty_map() {
        let mut m = make(); // default config — merge_similar: None
        m.tick(
            &[1.0, 0.0, 0.0, 1.0],
            &ModalInput {
                class: Some(1),
                event_time: 0,
            },
        );
        let map = m.maintain();
        assert!(map.is_empty());
    }

    #[test]
    fn kernel_class_routes_correctly() {
        let mut m = make();
        m.tick(
            &[1.0, 0.0, 0.0, 1.0],
            &ModalInput {
                class: Some(1),
                event_time: 0,
            },
        );
        let n = m.kernel_count();
        for i in 0..n {
            let _ = m.kernel_class(i); // must not panic
        }
    }
}
