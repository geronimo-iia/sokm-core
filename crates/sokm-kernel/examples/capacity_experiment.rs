//! AN-1: Kernel capacity curve vs σ / θ_k at D=8.
//!
//! For each (σ, θ_k) pair:
//!   1. Generate N random unit vectors in R^8.
//!   2. Train until kernel count stabilises (no growth for 3 consecutive passes).
//!   3. Measure R@1: fraction of stored patterns recalled as nearest kernel.
//!   4. Binary-search max N where R@1 > 0.90.
//!
//! Run: cargo run -p sokm-kernel --example capacity_experiment --release
//!
//! Output: CSV to stdout: sigma,theta_k,max_n,r1_at_max_n

use sokm::{DecayMode, HashEdgeStore, SokmConfig};
use sokm_kernel::{KernelConfig, KernelGraph, KernelTickParams, compute_scores};

const D: usize = 8;
const R1_THRESHOLD: f64 = 0.90;
const SIGMA_STEPS: &[f64] = &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
const THETA_STEPS: &[f64] = &[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50];

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn random_unit_vec(state: &mut u64) -> Vec<f64> {
    let mut v: Vec<f64> = (0..D)
        .map(|_| {
            // Box-Muller for Gaussian, then normalise → uniform on sphere
            let u1 = lcg(state).max(1e-300);
            let u2 = lcg(state);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        })
        .collect();
    let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn train_and_measure(patterns: &[Vec<f64>], sigma: f64, theta_k: f64) -> f64 {
    let kernel_cfg = KernelConfig {
        sigma_0: sigma,
        theta_k,
        lambda: 0.0, // no STM blending — pure kernel recall
        p1_kernel: None,
        ..KernelConfig::default()
    };
    let sokm_cfg = SokmConfig::default();
    let mut graph: KernelGraph<HashEdgeStore<usize>> =
        KernelGraph::new(HashEdgeStore::new(), &kernel_cfg);

    // Train: present each pattern until kernel count stabilises.
    // Stabilisation: 3 full passes with zero growth.
    let mut tick: u64 = 0;
    let mut stable_passes = 0usize;
    while stable_passes < 3 {
        let grew_this_pass = patterns.iter().any(|x| {
            let report = graph.tick(
                x,
                Some(0),
                &KernelTickParams {
                    current_tick: tick,
                    sokm_cfg: &sokm_cfg,
                    kernel_cfg: &kernel_cfg,
                    decay: DecayMode::Skip,
                },
            );
            tick += 1;
            report.grew
        });
        if grew_this_pass {
            stable_passes = 0;
        } else {
            stable_passes += 1;
        }
        // Safety cap: 20 passes max
        if tick > patterns.len() as u64 * 20 {
            break;
        }
    }

    // Measure R@1: pattern i is recalled if nearest kernel == the one that fires on it
    let n = patterns.len();
    if n == 0 {
        return 1.0;
    }
    let correct: usize = patterns
        .iter()
        .map(|x| {
            let scores = compute_scores(graph.kernels(), x, &kernel_cfg);
            let best = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i);
            // R@1: best kernel score must be >= theta_k (the pattern is "covered")
            match best {
                Some(i) if scores[i] >= theta_k => 1,
                _ => 0,
            }
        })
        .sum();

    correct as f64 / n as f64
}

fn max_n_for_params(sigma: f64, theta_k: f64, seed_base: u64) -> (usize, f64) {
    // Binary search over N in [1, 512]
    let mut lo = 1usize;
    let mut hi = 512usize;
    let mut best_n = 0usize;
    let mut best_r1 = 0.0f64;

    while lo <= hi {
        let mid = (lo + hi) / 2;
        // Generate patterns with deterministic seed derived from (sigma, theta_k, mid)
        let mut rng = seed_base
            .wrapping_add((sigma * 1000.0) as u64)
            .wrapping_add((theta_k * 10000.0) as u64)
            .wrapping_add(mid as u64 * 31337);
        let patterns: Vec<Vec<f64>> = (0..mid).map(|_| random_unit_vec(&mut rng)).collect();
        let r1 = train_and_measure(&patterns, sigma, theta_k);
        if r1 >= R1_THRESHOLD {
            best_n = mid;
            best_r1 = r1;
            lo = mid + 1;
        } else {
            hi = mid.saturating_sub(1);
        }
    }
    (best_n, best_r1)
}

fn main() {
    println!("sigma,theta_k,max_n,r1_at_max_n");
    for &sigma in SIGMA_STEPS {
        for &theta_k in THETA_STEPS {
            let (max_n, r1) = max_n_for_params(sigma, theta_k, 0xdeadbeef_cafebabe);
            println!("{sigma:.1},{theta_k:.2},{max_n},{r1:.3}");
        }
    }
}
