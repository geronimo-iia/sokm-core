//! Demonstrates directed cross-modal class equivalence via `ClassAlignment`.
//!
//! Shows:
//!   - Without alignment: cross edges do NOT strengthen when class IDs differ
//!   - After `alignment.declare(0, 1, 1, 2)`: cross edges DO strengthen
//!   - Before/after cross edge counts confirm the effect
//!
//! Run: cargo run -p sokm-multimodal --example class_alignment

use sokm::{ClassAlignment, HashEdgeStore, ModalInput};
use sokm_kernel::ConfiguredModality;
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

fn make_modality() -> ConfiguredModality<HashEdgeStore<usize>> {
    let cfg = GestaltConfig::default();
    ConfiguredModality::new(HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())
}

fn run_ticks(net: &mut ModalNetwork, start_t: u64, ticks: u64) -> (usize, u64) {
    let mut total_strengthened = 0usize;
    for t in start_t..start_t + ticks {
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
        total_strengthened += report.cross_strengthened;
    }
    (total_strengthened, start_t + ticks)
}

fn main() {
    let cross_cfg = CrossSokmConfig {
        require_class_match: true,
        ..CrossSokmConfig::default()
    };

    // ── Phase 1: without alignment ─────────────────────────────────────────────
    // audio uses class 1, semantic uses class 2 — different IDs, no alignment.
    // Cross edges must NOT strengthen.
    let mut net = ModalNetwork::new(cross_cfg.clone());
    let audio = net.add_modality(Box::new(make_modality()));
    let semantic = net.add_modality(Box::new(make_modality()));
    net.connect(audio, semantic).unwrap();
    net.connect(semantic, audio).unwrap();

    let (strengthened_before, next_t) = run_ticks(&mut net, 0, 20);
    let edges_before = net.cross_edge_count(audio, semantic);

    println!("=== Without alignment (class 1 ≠ class 2) ===");
    println!("  cross_strengthened over 20 ticks: {strengthened_before}");
    println!("  cross edge count (audio→semantic): {edges_before}");
    assert_eq!(
        strengthened_before, 0,
        "cross edges must not fire on class mismatch"
    );
    assert_eq!(edges_before, 0, "no cross edges should form");

    // ── Phase 2: with alignment ────────────────────────────────────────────────
    // Declare modal 0 class 1 ≡ modal 1 class 2.  Now cross edges must strengthen.
    let mut alignment = ClassAlignment::default();
    alignment.declare(audio, 1, semantic, 2);
    net.set_alignment(Some(alignment));

    let (strengthened_after, _) = run_ticks(&mut net, next_t, 20);
    let edges_after = net.cross_edge_count(audio, semantic);

    println!("\n=== With alignment (modal 0 class 1 ≡ modal 1 class 2) ===");
    println!("  cross_strengthened over 20 ticks: {strengthened_after}");
    println!("  cross edge count (audio→semantic): {edges_after}");
    assert!(
        strengthened_after > 0,
        "cross edges must fire after alignment declaration"
    );
    assert!(edges_after > 0, "cross edges must form after alignment");

    println!("\nAll checks passed.");
}
