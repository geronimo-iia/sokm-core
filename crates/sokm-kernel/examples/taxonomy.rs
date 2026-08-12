//! Demonstrates `ClassRegistry`, `NetworkOntology`, and the `newly_labelled` event surface.
//!
//! Shows:
//!   - Defining a class taxonomy (names, reverse lookup, next_available)
//!   - Attaching `ModalityDescriptor`s to a `NetworkOntology`
//!   - Reading `newly_labelled` events from `ModalityReport` via `ConfiguredModality`
//!   - Human-readable activation labels via `describe_activation`
//!
//! Run: cargo run -p sokm-kernel --example taxonomy

use sokm::{
    ClassEntry, ClassRegistry, HashEdgeStore, ModalInput, Modality, ModalityDescriptor,
    NetworkOntology, SokmConfig,
};
use sokm_kernel::{ConfiguredModality, KernelConfig, store::DefaultKernelStore};

fn main() {
    // ── 1. Build a class taxonomy ──────────────────────────────────────────────
    let mut registry = ClassRegistry::default();
    registry.register(
        1,
        ClassEntry {
            name: "bark".into(),
            description: Some("short impulsive sound".into()),
            created_tick: 0,
        },
    );
    registry.register(
        2,
        ClassEntry {
            name: "engine".into(),
            description: Some("sustained low-frequency hum".into()),
            created_tick: 0,
        },
    );

    println!("=== Class taxonomy ===");
    let mut sorted: Vec<_> = registry.iter().collect();
    sorted.sort_by_key(|(id, _)| *id);
    for (id, entry) in &sorted {
        println!("  {id} → {}", entry.name);
    }

    // Reverse lookup: name → id
    println!(
        "\nReverse lookup 'bark'    → {:?}",
        registry.class_for_name("bark")
    );
    println!("Fallback for unknown id 99 → {}", registry.get_or_name(99));
    println!(
        "Next available id          → {:?}",
        registry.next_available()
    );

    // ── 2. Build a network ontology ────────────────────────────────────────────
    let mut ontology = NetworkOntology::default();
    let audio_idx = ontology.add_modality(ModalityDescriptor {
        name: "audio".into(),
        domain: Some("acoustic".into()),
        description: Some("raw audio feature vectors".into()),
        input_dim: Some(2),
    });
    let semantic_idx = ontology.add_modality(ModalityDescriptor {
        name: "semantic".into(),
        domain: Some("text".into()),
        input_dim: Some(2),
        ..Default::default()
    });
    *ontology.classes_for_mut(audio_idx) = registry;

    println!("\n=== Modality ontology ===");
    for (idx, desc) in ontology.iter() {
        println!("  modality {idx}: {} (domain={:?})", desc.name, desc.domain);
    }

    println!("\n=== describe_activation ===");
    println!(
        "  audio / class 1    → {}",
        ontology.describe_activation(audio_idx, Some(1))
    );
    println!(
        "  audio / no class   → {}",
        ontology.describe_activation(audio_idx, None)
    );
    println!(
        "  semantic / class 2 → {}",
        ontology.describe_activation(semantic_idx, Some(2))
    );
    println!(
        "  out-of-range idx   → {}",
        ontology.describe_activation(99, Some(1))
    );

    // Reverse lookup: name → index
    if let Some((idx, _)) = ontology.modality_by_name("audio") {
        println!("\nReverse lookup 'audio' → modality {idx}");
    }

    // ── 3. Observe newly_labelled events via class inheritance ─────────────────
    //
    // Set label_inherit_threshold = 3: an unlabelled kernel inherits the class of
    // a labelled co-activated neighbour after 3 joint activations.
    let mut modality: ConfiguredModality<_, DefaultKernelStore> = ConfiguredModality::new(
        HashEdgeStore::new(),
        SokmConfig::default(),
        KernelConfig {
            label_inherit_threshold: Some(3),
            ..KernelConfig::default()
        },
    );

    println!("\n=== newly_labelled events (inherit_threshold=3) ===");

    // Tick 0: grow an unlabelled kernel at [0.0, 0.0]
    let r0 = modality.tick(
        &[0.0, 0.0],
        &ModalInput {
            class: None,
            event_time: 0,
        },
    );
    println!("tick 0: grew={} unlabelled kernel seeded at [0,0]", r0.grew);

    // Tick 1: grow a labelled kernel at [2.0, 0.0]
    // Distance = 2.0; Gaussian = exp(-4) ≈ 0.018 < theta_k → kernel 0 not excited → new kernel grows.
    let r1 = modality.tick(
        &[2.0, 0.0],
        &ModalInput {
            class: Some(1),
            event_time: 1,
        },
    );
    println!(
        "tick 1: grew={} labelled kernel (class=bark) seeded at [2,0]",
        r1.grew
    );

    // Ticks 2–N: present inputs at [1.0, 0.0] — equidistant from both kernels.
    // Gaussian = exp(-1) ≈ 0.37 > theta_k → both kernels co-activate each tick.
    // Once co-activation count hits 3, kernel 0 inherits class 1.
    let mixed = [1.0, 0.0];
    for t in 2u64..=10 {
        let r = modality.tick(
            &mixed,
            &ModalInput {
                class: Some(1),
                event_time: t,
            },
        );
        if !r.newly_labelled.is_empty() {
            for (kernel_idx, class) in &r.newly_labelled {
                let label = ontology.describe_activation(audio_idx, Some(*class));
                println!("tick {t}: kernel {kernel_idx} inherited → {label}");
            }
        }
    }

    // Final kernel label state
    let n = modality.kernel_count();
    println!("\nAfter 11 ticks: {n} kernel(s)");
    for i in 0..n {
        let class_str = modality
            .kernel_class(i)
            .map(|c| ontology.classes_for(audio_idx).get_or_name(c))
            .unwrap_or_else(|| "unlabelled".into());
        println!("  kernel {i} → {class_str}");
    }
}
