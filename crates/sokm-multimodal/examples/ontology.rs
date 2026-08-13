//! Demonstrates `ModalNetworkBuilder::build_with_ontology` and `NetworkTickReport::newly_labelled`.
//!
//! Shows:
//!   - Attaching `ModalityDescriptor`s to a `ModalNetwork` via the builder
//!   - Accessing the resulting `NetworkOntology`
//!   - Reading `newly_labelled` triples from `NetworkTickReport`
//!   - Human-readable activation labels across modalities
//!
//! Run: cargo run -p sokm-multimodal --example ontology

use sokm::{ClassEntry, HashEdgeStore, ModalInput, ModalityDescriptor};
use sokm_kernel::{ConfiguredModality, KernelConfig, store::DefaultKernelStore};
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetworkBuilder};

type Mod = ConfiguredModality<HashEdgeStore<usize>, DefaultKernelStore>;

fn make_modality(cfg: &GestaltConfig) -> Mod {
    ConfiguredModality::new(
        HashEdgeStore::new(),
        cfg.sokm.clone(),
        KernelConfig {
            label_inherit_threshold: Some(3),
            ..cfg.kernel.clone()
        },
    )
}

fn main() {
    let cfg = GestaltConfig::default();

    // ── Build network + ontology ───────────────────────────────────────────────
    let (mut net, mut ontology) = ModalNetworkBuilder::new(CrossSokmConfig::default())
        .add_modality(Box::new(make_modality(&cfg)))
        .with_descriptor(ModalityDescriptor {
            name: "audio".into(),
            domain: Some("acoustic".into()),
            input_dim: Some(2),
            ..Default::default()
        })
        .add_modality(Box::new(make_modality(&cfg)))
        .with_descriptor(ModalityDescriptor {
            name: "semantic".into(),
            domain: Some("text".into()),
            input_dim: Some(2),
            ..Default::default()
        })
        .build_with_ontology()
        .expect("valid build");

    let audio_idx = 0usize;
    let semantic_idx = 1usize;

    // Register classes
    ontology.classes_for_mut(audio_idx).register(
        1,
        ClassEntry {
            name: "bark".into(),
            description: None,
            created_tick: 0,
        },
    );
    ontology.classes_for_mut(semantic_idx).register(
        2,
        ClassEntry {
            name: "topic".into(),
            description: None,
            created_tick: 0,
        },
    );

    println!("=== Modality ontology ===");
    for (idx, desc) in ontology.iter() {
        println!("  modality {idx}: {} (domain={:?})", desc.name, desc.domain);
    }

    // Reverse lookup: LLM knows "audio" → needs its index
    if let Some((idx, _)) = ontology.modality_by_name("audio") {
        println!("\nReverse: 'audio' → modality {idx}");
    }

    // ── Seed kernels ───────────────────────────────────────────────────────────
    // Tick 0: grow unlabelled kernels far from labelled ones
    net.tick(
        &[&[0.0, 0.0], &[0.0, 0.0]],
        &[
            ModalInput {
                class: None,
                event_time: 0,
            },
            ModalInput {
                class: None,
                event_time: 0,
            },
        ],
    );

    // Tick 1: grow labelled kernels at [2.0, 0.0]
    net.tick(
        &[&[2.0, 0.0], &[2.0, 0.0]],
        &[
            ModalInput {
                class: Some(1),
                event_time: 1,
            },
            ModalInput {
                class: Some(2),
                event_time: 1,
            },
        ],
    );

    // ── Run ticks and watch for inheritance ────────────────────────────────────
    println!("\n=== NetworkTickReport::newly_labelled (inherit_threshold=3) ===");
    for t in 2u64..=12 {
        let report = net.tick(
            &[&[1.0, 0.0], &[1.0, 0.0]],
            &[
                ModalInput {
                    class: Some(1),
                    event_time: t,
                },
                ModalInput {
                    class: Some(2),
                    event_time: t,
                },
            ],
        );
        if !report.newly_labelled.is_empty() {
            for (modal_idx, kernel_idx, class) in &report.newly_labelled {
                let label = ontology.describe_activation(*modal_idx, Some(*class));
                println!("tick {t}: modal={modal_idx} kernel={kernel_idx} → {label}");
            }
        }
        println!(
            "  tick {t}: cross_strengthened={}",
            report.cross_strengthened
        );
    }

    // ── describe_activation examples ──────────────────────────────────────────
    println!("\n=== describe_activation ===");
    println!("  {}", ontology.describe_activation(audio_idx, Some(1))); // audio/bark
    println!("  {}", ontology.describe_activation(semantic_idx, Some(2))); // semantic/topic
    println!("  {}", ontology.describe_activation(audio_idx, None)); // audio/unlabelled
    println!("  {}", ontology.describe_activation(99, Some(1))); // unknown_99/bark
}
