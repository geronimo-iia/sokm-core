//! SNLI cross-modal retrieval benchmark.
//!
//! Loads CLIP ViT-B/32 text embeddings from `snli_embeddings.bin` (produced by
//! `prepare_snli.py`), trains a `ModalNetwork` on 70% of pairs, evaluates
//! R@K / MedR / MRR on the remaining 30%.
//!
//! Two modalities: premise (m0) and hypothesis (m1).
//! Two classes: entailment (0) and contradiction (1).
//! Cross-modal binding: premise and hypothesis of the same class strengthen
//! their cross-edge via Hebbian learning.
//!
//! Copy to `crates/sokm-multimodal/examples/eval_snli.rs` and run:
//!
//! ```text
//! cargo run -p sokm-multimodal --example eval_snli -- \
//!     docs/experiments/snli-cross-modal/snli_embeddings.bin
//! ```
//!
//! # Config
//!
//! D=512 runs: empirically derived (capacity curve in `docs/theory.md` §2 applies
//! to D=8 only; pairwise distances concentrate at D=512).
//!
//! D=32 run: `sigma_0` derived from vMF κ estimate printed by `prepare_snli.py --pca 32`.
//! See `docs/theory.md` §3 and `.claude/design/vmf-sigma-calibration.md`.

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::process;

use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::{ConfiguredModality, KernelConfig};
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

const MAGIC: &[u8; 8] = b"SOKMSNLI";
const TRAIN_FRAC: f64 = 0.7;
const N_EPOCHS: usize = 5;

// ─── Binary loader ────────────────────────────────────────────────────────────

struct Dataset {
    dim: usize,
    premise_embs: Vec<Vec<f32>>,
    hyp_embs: Vec<Vec<f32>>,
    labels: Vec<u32>,
}

fn load_bin(path: &Path) -> Result<Dataset, String> {
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut r = BufReader::new(f);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != MAGIC {
        return Err(format!("bad magic — expected SOKMSNLI, got {:?}", magic));
    }

    let mut buf8 = [0u8; 8];
    r.read_exact(&mut buf8).map_err(|e| e.to_string())?;
    let n = u64::from_le_bytes(buf8) as usize;
    r.read_exact(&mut buf8).map_err(|e| e.to_string())?;
    let dim = u64::from_le_bytes(buf8) as usize;

    let read_matrix = |r: &mut BufReader<File>| -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::with_capacity(n);
        let mut buf = vec![0u8; dim * 4];
        for _ in 0..n {
            r.read_exact(&mut buf).map_err(|e| e.to_string())?;
            let row: Vec<f32> = buf
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            out.push(row);
        }
        Ok(out)
    };

    let premise_embs = read_matrix(&mut r)?;
    let hyp_embs = read_matrix(&mut r)?;

    let mut lbuf = vec![0u8; n * 4];
    r.read_exact(&mut lbuf).map_err(|e| e.to_string())?;
    let labels: Vec<u32> = lbuf
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();

    Ok(Dataset {
        dim,
        premise_embs,
        hyp_embs,
        labels,
    })
}

// ─── Network ──────────────────────────────────────────────────────────────────

fn build_net(dim: usize, sigma_0: f64, theta_k: f64, sigma_lr: Option<f64>) -> (ModalNetwork, usize, usize) {
    let cfg = GestaltConfig {
        kernel: KernelConfig {
            sigma_0,
            theta_k,
            sigma_lr,
            ..KernelConfig::default()
        },
        cross: CrossSokmConfig {
            require_class_match: true,
            ..CrossSokmConfig::default()
        },
        ..GestaltConfig::default()
    };
    let make = || {
        ConfiguredModality::<HashEdgeStore<usize>>::new(
            HashEdgeStore::new(),
            cfg.sokm.clone(),
            cfg.kernel.clone(),
        )
    };
    let _ = dim; // dim is used by caller to select config; network is dim-agnostic
    let mut net = ModalNetwork::new(cfg.cross);
    let m0 = net.add_modality(Box::new(make()));
    let m1 = net.add_modality(Box::new(make()));
    net.connect(m0, m1).unwrap();
    net.connect(m1, m0).unwrap();
    (net, m0, m1)
}

// ─── Training ─────────────────────────────────────────────────────────────────

fn train(
    net: &mut ModalNetwork,
    ds: &Dataset,
    indices: &[usize],
    kernel_class: &mut HashMap<(usize, usize), u32>,
) {
    let mut t = 0u64;
    for _epoch in 0..N_EPOCHS {
        for &i in indices {
            let p: Vec<f64> = ds.premise_embs[i].iter().map(|&v| v as f64).collect();
            let h: Vec<f64> = ds.hyp_embs[i].iter().map(|&v| v as f64).collect();
            let cls = ds.labels[i];
            let inputs = [
                ModalInput {
                    class: Some(cls),
                    event_time: t,
                },
                ModalInput {
                    class: Some(cls),
                    event_time: t,
                },
            ];
            let report = net.tick(&[&p, &h], &inputs);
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

// ─── Evaluation ───────────────────────────────────────────────────────────────

struct Metrics {
    r1: f64,
    r5: f64,
    r10: f64,
    med_r: f64,
    mrr: f64,
}

fn evaluate(
    net: &ModalNetwork,
    ds: &Dataset,
    indices: &[usize],
    kernel_class: &HashMap<(usize, usize), u32>,
    src: usize,
    dst: usize,
    use_premise_as_query: bool,
) -> Metrics {
    let mut ranks: Vec<usize> = Vec::with_capacity(indices.len());
    for &i in indices {
        let q_f32 = if use_premise_as_query {
            &ds.premise_embs[i]
        } else {
            &ds.hyp_embs[i]
        };
        let q: Vec<f64> = q_f32.iter().map(|&v| v as f64).collect();
        let cls = ds.labels[i];
        let results = net.recall(src, &q, dst);
        let rank = results
            .iter()
            .position(|(ki, _)| kernel_class.get(&(dst, *ki)) == Some(&cls))
            .map(|p| p + 1)
            .unwrap_or(results.len() + 1);
        ranks.push(rank);
    }
    let n = ranks.len() as f64;
    let mut sorted = ranks.clone();
    sorted.sort_unstable();
    let med_r = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2] as f64
    } else {
        let m = sorted.len() / 2;
        (sorted[m - 1] + sorted[m]) as f64 / 2.0
    };
    Metrics {
        r1: ranks.iter().filter(|&&r| r <= 1).count() as f64 / n,
        r5: ranks.iter().filter(|&&r| r <= 5).count() as f64 / n,
        r10: ranks.iter().filter(|&&r| r <= 10).count() as f64 / n,
        med_r,
        mrr: ranks.iter().map(|&r| 1.0 / r as f64).sum::<f64>() / n,
    }
}

// ─── Main ─────────────────────────────────────────────────────────────────────

fn main() {
    let bin_path = env::args()
        .nth(1)
        .unwrap_or_else(|| "snli_embeddings.bin".into());
    let path = Path::new(&bin_path);

    if !path.exists() {
        eprintln!("snli_embeddings.bin not found — run prepare_snli.py first.");
        eprintln!("  uv run prepare_snli.py --out {bin_path}");
        process::exit(0);
    }

    let ds = match load_bin(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("load error: {e}");
            process::exit(1);
        }
    };

    let n = ds.labels.len();
    let n_train = (n as f64 * TRAIN_FRAC) as usize;
    let n_classes = ds.labels.iter().copied().max().unwrap_or(0) + 1;
    let dim = ds.dim;

    println!("SNLI Cross-Modal Retrieval Benchmark");
    println!(
        "  {n} pairs  {n_train} train  {} test  {n_classes} classes  D={dim}",
        n - n_train
    );
    println!("  modalities: premise (m0) ↔ hypothesis (m1)");
    println!("  classes: 0=entailment  1=contradiction");

    let train_idx: Vec<usize> = (0..n_train).collect();
    let test_idx: Vec<usize> = (n_train..n).collect();

    // D=512 runs: empirically derived sigma_0/theta_k
    // D=32 run:   sigma_0/theta_k from vMF κ hint printed by prepare_snli.py --pca 32
    //             Update these values after running: uv run prepare_snli.py --n 1000 --pca 32
    let runs: &[(&str, f64, f64, Option<f64>)] = if dim == 32 {
        &[
            // D=32 score diagnostic (snli_embeddings.bin, 1000 pairs):
            //   sigma=0.50  intra=0.079  inter=0.002  ratio=41
            //   sigma=0.74  intra=0.202  inter=0.031  ratio=6.5
            // sigma=0.5 has the best intra/inter separation at D=32.
            // theta_k=0.04 sits between inter (0.002) and intra (0.079).
            ("D=32 fixed σ",             0.5, 0.04, None),
            ("D=32 adaptive σ (α=0.1)", 0.5, 0.04, Some(0.1)),
        ]
    } else {
        &[
            ("fixed σ",             0.5, 0.10, None),
            ("adaptive σ (α=0.1)", 0.5, 0.10, Some(0.1)),
        ]
    };

    for &(label, sigma_0, theta_k, sigma_lr) in runs {
        println!("\n─── {label} ───");
        let (mut net, m0, m1) = build_net(dim, sigma_0, theta_k, sigma_lr);
        let mut kernel_class: HashMap<(usize, usize), u32> = HashMap::new();

        print!("Training ({N_EPOCHS} epochs) … ");
        train(&mut net, &ds, &train_idx, &mut kernel_class);
        println!("done");

        println!(
            "  premise kernels={}  hypothesis kernels={}  edges p→h={}  edges h→p={}  labelled={}",
            net.kernel_count(m0),
            net.kernel_count(m1),
            net.cross_edge_count(m0, m1),
            net.cross_edge_count(m1, m0),
            kernel_class.len(),
        );

        let fwd = evaluate(&net, &ds, &test_idx, &kernel_class, m0, m1, true);
        let rev = evaluate(&net, &ds, &test_idx, &kernel_class, m1, m0, false);
        let n_m1 = net.kernel_count(m1).max(1) as f64;

        println!("\n| Metric | p→h   | h→p   | random (p→h) |");
        println!("|--------|-------|-------|-------------|");
        println!(
            "| R@1    | {:.3} | {:.3} | {:.4}       |",
            fwd.r1,
            rev.r1,
            1.0 / n_m1
        );
        println!(
            "| R@5    | {:.3} | {:.3} | {:.4}       |",
            fwd.r5,
            rev.r5,
            5.0 / n_m1
        );
        println!(
            "| R@10   | {:.3} | {:.3} | {:.4}       |",
            fwd.r10,
            rev.r10,
            10.0 / n_m1
        );
        println!(
            "| MedR   | {:.1}   | {:.1}   | {:.1}         |",
            fwd.med_r,
            rev.med_r,
            n_m1 / 2.0
        );
        println!(
            "| MRR    | {:.3} | {:.3} | {:.5}      |",
            fwd.mrr,
            rev.mrr,
            1.0 / n_m1
        );
    }

    println!("\nNote: 2 coarse classes (entailment / contradiction).");
    println!("Results reflect associative generalisation within semantic relation type.");
    if dim == 32 {
        println!("D=32: PCA-projected + re-normalised. sigma_0/theta_k from vMF κ hint.");
    }
}
