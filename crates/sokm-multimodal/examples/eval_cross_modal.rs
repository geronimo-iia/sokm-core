//! B23: Cross-modal retrieval benchmark (R@K, MedR, MRR).
//!
//! 10-class synthetic Gaussian data, D=8 per modality, σ=0.2.
//! Trains ModalNetwork on 70% of N=1000 pairs (10 epochs), evaluates on 30%.

use std::collections::HashMap;

use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::{ConfiguredModality, KernelConfig};
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

const DIM: usize = 8;
const N_CLASSES: u32 = 10;
const SIGMA: f64 = 0.2;
const N_PAIRS: usize = 1000;
const N_TRAIN: usize = 700;
const N_EPOCHS: usize = 10;
const PAIRS_PER_CLASS: usize = N_PAIRS / N_CLASSES as usize; // 100

// ─── PRNG (xorshift64, zero deps) ────────────────────────────────────────────

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed | 1) }
    fn next(&mut self) -> u64 { self.0^=self.0<<13; self.0^=self.0>>7; self.0^=self.0<<17; self.0 }
    fn f64(&mut self) -> f64 { (self.next()>>11) as f64 * (1.0/(1u64<<53) as f64) }
    fn normal(&mut self) -> f64 {
        let u1 = self.f64().max(1e-10);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ─── Cluster centers (binary hash) ───────────────────────────────────────────
//
// code = (class*25 + modality*128) as u8
// 25*k mod 256 is never a power-of-2 for k in 1..9, so min Hamming distance
// between any two class codes is ≥3. Euclidean distance = 0.6*sqrt(hamming) ≥ 1.04.
// modality=1 uses offset 128 → entirely different patterns from modality=0.

fn center(modality: usize, class: u32) -> [f64; DIM] {
    let code = ((class * 25).wrapping_add(modality as u32 * 128)) as u8;
    let mut v = [0.0f64; DIM];
    for d in 0..DIM {
        v[d] = if (code >> d) & 1 == 1 { 0.8 } else { 0.2 };
    }
    v
}

fn sample_pair(rng: &mut Rng, class: u32) -> ([f64; DIM], [f64; DIM]) {
    let c1 = center(0, class);
    let c2 = center(1, class);
    let mut x1 = [0.0f64; DIM];
    let mut x2 = [0.0f64; DIM];
    for d in 0..DIM {
        x1[d] = (c1[d] + rng.normal() * SIGMA).clamp(0.0, 1.0);
        x2[d] = (c2[d] + rng.normal() * SIGMA).clamp(0.0, 1.0);
    }
    (x1, x2)
}

// ─── Dataset ─────────────────────────────────────────────────────────────────

fn make_dataset(rng: &mut Rng) -> Vec<([f64; DIM], [f64; DIM], u32)> {
    let mut v: Vec<([f64; DIM], [f64; DIM], u32)> = Vec::with_capacity(N_PAIRS);
    for c in 0..N_CLASSES {
        for _ in 0..PAIRS_PER_CLASS {
            let (x1, x2) = sample_pair(rng, c);
            v.push((x1, x2, c));
        }
    }
    // Fisher-Yates shuffle for balanced class distribution across train/test split
    for i in (1..v.len()).rev() {
        let j = rng.next() as usize % (i + 1);
        v.swap(i, j);
    }
    v
}

// ─── Network ─────────────────────────────────────────────────────────────────
//
// sigma_0=0.5, theta_k=0.15: discriminative memory regime for D=8.
// Default sigma_0=1.0 gives inter-cluster score≈0.58 >> any reasonable theta_k,
// so no separate kernel per class ever grows (novelty gate never fires).
// At sigma_0=0.5: inter-cluster score≈0.115 < theta_k=0.15 → kernel grows.
// Intra-cluster score at 2σ_data=0.4: exp(-0.4²/0.5) ≈ 0.73 >> theta_k → activates.
// Capacity=63 at (σ=0.5, θ_k=0.15) per docs/theory.md §2. Sufficient for 10 classes.

fn build_net() -> (ModalNetwork, usize, usize) {
    let cfg = GestaltConfig {
        kernel: KernelConfig {
            sigma_0: 0.5,
            theta_k: 0.15,
            ..KernelConfig::default()
        },
        cross: CrossSokmConfig { require_class_match: true, ..CrossSokmConfig::default() },
        ..GestaltConfig::default()
    };
    let make = || {
        ConfiguredModality::<HashEdgeStore<usize>>::new(
            HashEdgeStore::new(), cfg.sokm.clone(), cfg.kernel.clone()
        )
    };
    let mut net = ModalNetwork::new(cfg.cross);
    let m0 = net.add_modality(Box::new(make()));
    let m1 = net.add_modality(Box::new(make()));
    net.connect(m0, m1).unwrap();
    net.connect(m1, m0).unwrap();
    (net, m0, m1)
}

// ─── Training ────────────────────────────────────────────────────────────────
//
// Accumulate kernel→class from ModalityReport.activated each tick.
// activated: Vec<(kernel_idx, Option<u32>)> — class_opt is set at kernel grow()
// time from ModalInput::class, so all trained kernels appear here with their label.
// DO NOT use newly_labelled — that only fires for the label-inheritance mechanism
// (unlabelled kernels co-activating with labelled ones), not for initial creation.

fn train(
    net: &mut ModalNetwork,
    samples: &[([f64; DIM], [f64; DIM], u32)],
    kernel_class: &mut HashMap<(usize, usize), u32>,
) {
    let mut t = 0u64;
    for _epoch in 0..N_EPOCHS {
        for (x1, x2, cls) in samples {
            let inputs = [
                ModalInput { class: Some(*cls), event_time: t },
                ModalInput { class: Some(*cls), event_time: t },
            ];
            let report = net.tick(&[x1.as_slice(), x2.as_slice()], &inputs);
            for (mi, mr) in report.modalities.iter().enumerate() {
                for &(ki, cls_opt) in &mr.activated {
                    if let Some(c) = cls_opt {
                        kernel_class.insert((mi, ki), c);
                    }
                }
            }
            t += 1;
        }
    }
}

fn main() {
    let mut rng = Rng::new(42);
    let dataset = make_dataset(&mut rng);
    let (train_set, _test_set) = dataset.split_at(N_TRAIN);

    println!("B23 Cross-Modal Retrieval Benchmark");
    println!("  {N_PAIRS} pairs  {N_TRAIN} train  {} test  {N_CLASSES} classes  D={DIM}  sigma={SIGMA}",
        dataset.len() - N_TRAIN);

    let (mut net, m0, m1) = build_net();
    let mut kernel_class: HashMap<(usize, usize), u32> = HashMap::new();

    train(&mut net, train_set, &mut kernel_class);

    println!(
        "  m0 kernels={}  m1 kernels={}  edges 0→1={}  edges 1→0={}  labelled kernels={}",
        net.kernel_count(m0),
        net.kernel_count(m1),
        net.cross_edge_count(m0, m1),
        net.cross_edge_count(m1, m0),
        kernel_class.len(),
    );
}
