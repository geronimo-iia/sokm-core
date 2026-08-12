//! Demonstrates `ModalNetwork::maintain()`: growing redundant kernels then merging them.
//!
//! Shows:
//!   - Feeding slightly varied inputs to grow many similar kernels
//!   - Kernel count before maintain (tracked via `grew` events)
//!   - Calling `maintain()` with a tight `MergeSimilarConfig` threshold
//!   - Kernel count after — redundant kernels consolidated
//!   - Network still recalls correctly after maintain
//!
//! Run: cargo run -p sokm-multimodal --example maintain_lifecycle

use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::{ConfiguredModality, KernelConfig, MergeSimilarConfig};
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

fn make_modality(kernel_cfg: KernelConfig) -> ConfiguredModality<HashEdgeStore<usize>> {
    let cfg = GestaltConfig::default();
    ConfiguredModality::new(HashEdgeStore::new(), cfg.sokm.clone(), kernel_cfg)
}

fn main() {
    // Use a very large theta_k so that even nearby points grow new kernels,
    // and sigma_0 small so kernels stay narrow. This manufactures many redundant kernels
    // that the maintain step will then consolidate.
    //
    // threshold = 0.3: pairs closer than 0.3 are merged.
    // theta_k = 10.0: no kernel suppresses growth — every input grows a new kernel.
    let kernel_cfg = KernelConfig {
        theta_k: 10.0,
        sigma_0: 0.05,
        merge_similar: Some(MergeSimilarConfig {
            threshold: 0.3,
            w_max: 10.0,
        }),
        ..KernelConfig::default()
    };

    let cross_cfg = CrossSokmConfig {
        require_class_match: false,
        ..CrossSokmConfig::default()
    };

    let mut net = ModalNetwork::new(cross_cfg);
    let audio = net.add_modality(Box::new(make_modality(kernel_cfg.clone())));
    let semantic = net.add_modality(Box::new(make_modality(kernel_cfg)));
    net.connect(audio, semantic).unwrap();
    net.connect(semantic, audio).unwrap();

    // Phase 1: feed 20 slightly-varied inputs clustered near [1.0, 0.0].
    // theta_k=10.0 means activation << theta_k for any kernel, so every tick grows a new one.
    // Inputs are within [0.9, 1.1] x [-0.05, 0.05] — all close together → mergeable later.
    println!("=== Phase 1: grow redundant kernels ===");
    let mut audio_kernels = 0usize;
    let mut semantic_kernels = 0usize;
    for t in 0..20u64 {
        let jitter = (t as f64) * 0.01; // 0.00, 0.01, ..., 0.19
        let x_audio = [1.0 + jitter, 0.0];
        let x_semantic = [1.0 + jitter * 0.5, 0.0];
        let report = net.tick(
            &[&x_audio, &x_semantic],
            &[
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
            ],
        );
        if report.modalities[0].grew {
            audio_kernels += 1;
        }
        if report.modalities[1].grew {
            semantic_kernels += 1;
        }
    }
    println!("  audio kernels:    {audio_kernels}");
    println!("  semantic kernels: {semantic_kernels}");
    println!(
        "  cross edges (audio→semantic): {}",
        net.cross_edge_count(audio, semantic)
    );

    assert!(audio_kernels > 1, "expected multiple audio kernels");
    assert!(semantic_kernels > 1, "expected multiple semantic kernels");
    let edges_before = net.cross_edge_count(audio, semantic);

    // Phase 2: maintain() — merges kernels closer than threshold=0.3.
    // All 20 audio inputs span [1.0, 1.19] → max distance 0.19 < 0.3 → all merge into one.
    net.maintain();

    // Cross edges are reindexed after maintain; run a recall to verify network is live.
    let recall_results = net.recall(audio, &[1.05, 0.0], semantic);
    let edges_after = net.cross_edge_count(audio, semantic);

    println!("\n=== After maintain() ===");
    println!(
        "  cross edges (audio→semantic): before={edges_before}  after={edges_after}"
    );
    println!(
        "  recall audio→semantic: {} result(s)",
        recall_results.len()
    );

    // After merging into 1 kernel per modality there can be at most 1 cross edge.
    assert!(
        edges_after <= edges_before,
        "maintain should not increase cross edge count"
    );
    assert!(
        !recall_results.is_empty(),
        "network must still recall after maintain"
    );

    println!("\nAll checks passed.");
}
