use proptest::prelude::*;
use sokm::{DecayMode, EdgeStore, HashEdgeStore, SokmConfig};
use sokm_kernel::activation::gaussian;
use sokm_kernel::{KernelConfig, KernelGraph, KernelTickParams};

proptest! {
    #[test]
    fn gaussian_score_decreases_with_distance(
        dist1 in 0.0f64..5.0,
        dist2 in 0.0f64..5.0,
        sigma in 0.01f64..5.0,
    ) {
        let s1 = gaussian(&[dist1], &[0.0], sigma);
        let s2 = gaussian(&[dist2], &[0.0], sigma);
        if dist1 < dist2 {
            prop_assert!(s1 >= s2, "closer input must score >= farther: dist1={dist1} s1={s1} dist2={dist2} s2={s2}");
        }
    }
}

proptest! {
    #[test]
    fn edge_weights_bounded_by_w_max(
        w_max in 0.01f64..10.0,
        n_strengthen in 1usize..=20,
        score_a in 0.0f64..1.0,
        score_b in 0.0f64..1.0,
    ) {
        let cfg = SokmConfig {
            w_max,
            w_init: 0.01,
            delta: 0.1,
            xi: 0.01,
            min_weight: 0.0001,
            gamma: 0.9,
            p1: 1000,
        };
        let mut store: HashEdgeStore<u32> = HashEdgeStore::new();
        for tick in 1..=(n_strengthen as u64) {
            sokm::strengthen(&mut store, &[(0u32, score_a), (1u32, score_b)], tick, &cfg);
        }
        let w = store.get_weight(0, 1);
        prop_assert!(
            w <= w_max + 1e-10,
            "weight {w} exceeded w_max {w_max} after {n_strengthen} strengthen calls"
        );
    }
}

proptest! {
    #[test]
    fn kernel_count_non_decreasing_without_extinction(
        n_ticks in 1usize..=20,
    ) {
        let kernel_cfg = KernelConfig {
            theta_k: 2.0,
            sigma_0: 1.0,
            p1_kernel: None,
            ..KernelConfig::default()
        };
        let sokm_cfg = SokmConfig::default();
        let mut g: KernelGraph<HashEdgeStore<usize>> =
            KernelGraph::new(HashEdgeStore::new(), &kernel_cfg);
        let mut prev = g.kernel_count();

        for i in 0..n_ticks {
            let params = KernelTickParams {
                current_tick: i as u64 + 1,
                sokm_cfg: &sokm_cfg,
                kernel_cfg: &kernel_cfg,
                decay: DecayMode::Apply,
            };
            let x = [(i as f64) * 100.0];
            g.tick(&x, Some(0), &params);
            let current = g.kernel_count();
            prop_assert!(
                current >= prev,
                "kernel_count decreased at tick {i}: was {prev}, now {current}"
            );
            prev = current;
        }
    }
}
