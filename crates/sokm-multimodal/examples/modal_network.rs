//! Three-modality star network: audio + visual both connect to semantic.
//!
//! Demonstrates `ModalNetwork` construction, training, and multi-hop recall.

use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::ConfiguredModality;
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

fn make_modality() -> ConfiguredModality<HashEdgeStore<usize>> {
    let cfg = GestaltConfig::default();
    ConfiguredModality::new(HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())
}

fn main() {
    let cross_cfg = CrossSokmConfig::default();
    let mut net = ModalNetwork::new(cross_cfg);

    let audio = net.add_modality(Box::new(make_modality()));
    let visual = net.add_modality(Box::new(make_modality()));
    let semantic = net.add_modality(Box::new(make_modality()));

    net.connect(audio, semantic).unwrap();
    net.connect(semantic, audio).unwrap();
    net.connect(visual, semantic).unwrap();
    net.connect(semantic, visual).unwrap();

    // Train: present co-occurring stimuli under class 1.
    for t in 0..30u64 {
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
        let report = net.tick(
            &[
                &[1.0, 0.0, 0.0, 1.0],
                &[0.5, 0.5, 0.5, 0.5],
                &[0.8, 0.2, 0.2, 0.8],
            ],
            &inputs,
        );
        if t % 10 == 9 {
            println!(
                "tick {}: cross_strengthened={} cross_pruned={}",
                t + 1,
                report.cross_strengthened,
                report.cross_pruned,
            );
        }
    }

    // Direct recall: audio cue → semantic activations.
    let semantic_results = net.recall(audio, &[1.0, 0.0, 0.0, 1.0], semantic);
    println!("\naudio → semantic: {} activations", semantic_results.len());
    for (idx, score) in semantic_results.iter().take(3) {
        println!("  kernel[{idx}] score={score:.3}");
    }

    // Two-hop recall: audio → semantic → visual.
    let visual_results = net.recall_path(&[1.0, 0.0, 0.0, 1.0], &[audio, semantic, visual]);
    println!(
        "\naudio → semantic → visual: {} activations",
        visual_results.len()
    );
    for (idx, score) in visual_results.iter().take(3) {
        println!("  kernel[{idx}] score={score:.3}");
    }

    // Compact after training phase.
    net.compact(audio);
    net.compact(visual);
    net.compact(semantic);
    println!("\ncompact done");
}
