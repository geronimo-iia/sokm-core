//! AN-3: CrossEdgeStore rank analysis via SVD.
//!
//! Builds a synthetic ModalNetwork, trains it with co-activations across multiple
//! class groups, then for each registered cross edge:
//!   - Materialises the sparse weight matrix as a dense nalgebra DMatrix<f64>
//!   - Computes thin SVD
//!   - Reports matrix shape, numerical rank, top-10 singular values, effective rank (95% energy)

use nalgebra::{DMatrix, DVector};
use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::ConfiguredModality;
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

fn make_modality() -> ConfiguredModality<HashEdgeStore<usize>> {
    let cfg = GestaltConfig::default();
    ConfiguredModality::new(HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone())
}

/// Materialise CrossEdgeStore as a dense f64 matrix of shape `rows × cols`.
/// Dimensions inferred from max indices seen in edges.
fn dense_matrix(net: &ModalNetwork, src: usize, dst: usize) -> Option<DMatrix<f64>> {
    let store = net.cross_store(src, dst)?;
    if store.edge_count() == 0 {
        return None;
    }

    let (mut max_i, mut max_j) = (0usize, 0usize);
    for (i, j, _) in store.iter_edges() {
        max_i = max_i.max(i);
        max_j = max_j.max(j);
    }

    // Use kernel counts when available for correct matrix shape even if some
    // rows/cols have no edges.
    let rows = net.kernel_count(src).max(max_i + 1);
    let cols = net.kernel_count(dst).max(max_j + 1);

    let mut m = DMatrix::zeros(rows, cols);
    for (i, j, w) in store.iter_edges() {
        m[(i, j)] = w;
    }
    Some(m)
}

fn effective_rank(singular_values: &DVector<f64>, energy_fraction: f64) -> usize {
    let total: f64 = singular_values.iter().map(|s| s * s).sum();
    if total == 0.0 {
        return 0;
    }
    let target = total * energy_fraction;
    let mut cumsum = 0.0;
    for (k, s) in singular_values.iter().enumerate() {
        cumsum += s * s;
        if cumsum >= target {
            return k + 1;
        }
    }
    singular_values.len()
}

fn analyse_edge(net: &ModalNetwork, src: usize, dst: usize, label: &str) {
    let Some(m) = dense_matrix(net, src, dst) else {
        println!("  {label}: no trained edges");
        return;
    };

    let (rows, cols) = (m.nrows(), m.ncols());
    let edge_count = net
        .cross_store(src, dst)
        .map(|s| s.edge_count())
        .unwrap_or(0);

    // SVD — thin: singular values only needed, use full for the DVector.
    let svd = m.clone().svd(false, false);
    let sv = &svd.singular_values;

    let numerical_rank = sv.iter().filter(|&&s| s > 1e-9).count();
    let eff_rank_95 = effective_rank(sv, 0.95);
    let min_dim = rows.min(cols);

    let top10: Vec<f64> = sv.iter().take(10).copied().collect();

    println!("  {label}:");
    println!(
        "    matrix        : {rows}×{cols}  (edges={edge_count}, density={:.2}%)",
        100.0 * edge_count as f64 / (rows * cols) as f64
    );
    println!("    numerical rank: {numerical_rank} / {min_dim}  (threshold 1e-9)");
    println!("    effective rank: {eff_rank_95} / {min_dim}  (95% energy)");
    println!(
        "    low-rank ratio: {:.3}",
        eff_rank_95 as f64 / min_dim as f64
    );
    print!("    top-10 σ      :");
    for s in &top10 {
        print!("  {s:.4}");
    }
    println!();
}

fn main() {
    let cross_cfg = CrossSokmConfig {
        require_class_match: true,
        ..CrossSokmConfig::default()
    };

    let mut net = ModalNetwork::new(cross_cfg);
    let a = net.add_modality(Box::new(make_modality()));
    let b = net.add_modality(Box::new(make_modality()));
    net.connect(a, b).unwrap();
    net.connect(b, a).unwrap();

    // Phase 1: 3 distinct class groups — encourages multiple kernel clusters.
    let classes: &[u32] = &[1, 2, 3];
    let stimuli: &[(&[f64], &[f64])] = &[
        (&[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0]),
        (&[0.0, 1.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 0.0]),
        (&[0.0, 0.0, 1.0, 0.0], &[0.0, 0.0, 1.0, 0.0]),
    ];

    for round in 0..3 {
        let cls = classes[round];
        let (xa, xb) = stimuli[round];
        for t in 0..20u64 {
            let tick = round as u64 * 20 + t;
            let inputs = [
                ModalInput {
                    class: Some(cls),
                    event_time: tick,
                },
                ModalInput {
                    class: Some(cls),
                    event_time: tick,
                },
            ];
            net.tick(&[xa, xb], &inputs);
        }
    }

    // Phase 2: mixed co-activation (all three classes together) — encourages cross-class edges.
    for t in 0..10u64 {
        let tick = 60 + t;
        let inputs = [
            ModalInput {
                class: Some(1),
                event_time: tick,
            },
            ModalInput {
                class: Some(1),
                event_time: tick,
            },
        ];
        net.tick(&[&[0.3, 0.3, 0.3, 0.1], &[0.3, 0.3, 0.3, 0.1]], &inputs);
    }

    println!("=== AN-3 CrossEdgeStore Rank Analysis ===\n");
    println!(
        "kernels: modality-0={}, modality-1={}",
        net.kernel_count(a),
        net.kernel_count(b)
    );
    println!("cross edges a→b: {}", net.cross_edge_count(a, b));
    println!("cross edges b→a: {}", net.cross_edge_count(b, a));
    println!();

    analyse_edge(&net, a, b, "a→b");
    analyse_edge(&net, b, a, "b→a");

    println!("\n=== Interpretation ===");
    println!("Low-rank ratio near 1.0 → full rank (SVD compression not viable).");
    println!("Low-rank ratio << 1.0  → sparse associative pattern; SVD may compress.");
    println!("Typical SOKM cross-edge matrices are SPARSE but not low-rank:");
    println!("  diagonal or near-diagonal structure yields rank ≈ min(|src|,|dst|).");
    println!("B23 (SVD compression) is only worthwhile when effective_rank / min_dim < 0.3");
    println!("on REAL trained data with >> 100 kernels per modality.");
}
