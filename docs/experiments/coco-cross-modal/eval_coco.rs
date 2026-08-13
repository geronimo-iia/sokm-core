//! MS-COCO cross-modal retrieval benchmark.
//!
//! Loads CLIP ViT-B/32 embeddings from `coco_clip.bin` (produced by
//! `prepare_coco.py`), trains a `ModalNetwork` on 70% of pairs, evaluates
//! R@K / MedR / MRR on the remaining 30%.
//!
//! Run from the experiment folder:
//!
//! ```text
//! rustc --edition 2024 eval_coco.rs \
//!     --extern sokm=<path> --extern sokm_kernel=<path> --extern sokm_multimodal=<path> \
//!     -o eval_coco && ./eval_coco
//! ```
//!
//! Or copy into `crates/sokm-multimodal/examples/eval_coco.rs` and run:
//!
//! ```text
//! cargo run -p sokm-multimodal --example eval_coco -- coco_clip.bin
//! ```
//!
//! # Config rationale (D=512, L2-normalised CLIP embeddings)
//!
//! CLIP embeddings are L2-normalised unit vectors. For two unrelated images,
//! cosine similarity ≈ 0.2–0.35. The Gaussian kernel score is:
//!
//!   K(x, c) = exp(-‖x - c‖² / σ²)
//!
//! For unit vectors: ‖x - c‖² = 2(1 - cos(x,c)).
//! At cos=0.3 (unrelated): ‖x-c‖² ≈ 1.4 → K ≈ exp(-1.4/σ²).
//! At cos=0.8 (same class): ‖x-c‖² ≈ 0.4 → K ≈ exp(-0.4/σ²).
//!
//! Target: inter-class score < theta_k < intra-class score.
//! With sigma_0=1.2, theta_k=0.55:
//!   inter: exp(-1.4/1.44) ≈ 0.38 < 0.55 → novelty gate fires ✓
//!   intra: exp(-0.4/1.44) ≈ 0.76 > 0.55 → activates existing kernel ✓

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::process;

use sokm::{HashEdgeStore, ModalInput};
use sokm_kernel::{ConfiguredModality, KernelConfig};
use sokm_multimodal::{CrossSokmConfig, GestaltConfig, ModalNetwork};

const DIM: usize = 512;
const MAGIC: &[u8; 8] = b"SOKMCOCO";
const TRAIN_FRAC: f64 = 0.7;
const N_EPOCHS: usize = 5;

// ─── Binary loader ────────────────────────────────────────────────────────────

struct Dataset {
    image_embs: Vec<Vec<f32>>,
    text_embs: Vec<Vec<f32>>,
    labels: Vec<u32>,
}

fn load_bin(path: &Path) -> Result<Dataset, String> {
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut r = BufReader::new(f);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != MAGIC {
        return Err(format!("bad magic — expected SOKMCOCO, got {:?}", magic));
    }

    let mut buf8 = [0u8; 8];
    r.read_exact(&mut buf8).map_err(|e| e.to_string())?;
    let n = u64::from_le_bytes(buf8) as usize;
    r.read_exact(&mut buf8).map_err(|e| e.to_string())?;
    let dim = u64::from_le_bytes(buf8) as usize;
    if dim != DIM {
        return Err(format!("expected dim={DIM}, got {dim}"));
    }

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

    let image_embs = read_matrix(&mut r)?;
    let text_embs = read_matrix(&mut r)?;

    let mut lbuf = vec![0u8; n * 4];
    r.read_exact(&mut lbuf).map_err(|e| e.to_string())?;
    let labels: Vec<u32> = lbuf
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();

    Ok(Dataset {
        image_embs,
        text_embs,
        labels,
    })
}

// ─── Network ──────────────────────────────────────────────────────────────────

fn build_net() -> (ModalNetwork, usize, usize) {
    let cfg = GestaltConfig {
        kernel: KernelConfig {
            sigma_0: 1.2,
            theta_k: 0.55,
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
            let img = ds.image_embs[i]
                .iter()
                .map(|&v| v as f64)
                .collect::<Vec<_>>();
            let txt = ds.text_embs[i]
                .iter()
                .map(|&v| v as f64)
                .collect::<Vec<_>>();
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
            let report = net.tick(&[&img, &txt], &inputs);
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
    use_image_as_query: bool,
) -> Metrics {
    let mut ranks: Vec<usize> = Vec::with_capacity(indices.len());
    for &i in indices {
        let q_f32 = if use_image_as_query {
            &ds.image_embs[i]
        } else {
            &ds.text_embs[i]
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
    let bin_path = env::args().nth(1).unwrap_or_else(|| "coco_clip.bin".into());
    let path = Path::new(&bin_path);

    if !path.exists() {
        eprintln!("coco_clip.bin not found — run prepare_coco.py first.");
        eprintln!("  python prepare_coco.py --out {bin_path}");
        process::exit(0); // exit 0: not a test failure, just missing data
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

    println!("MS-COCO Cross-Modal Retrieval Benchmark");
    println!(
        "  {n} pairs  {n_train} train  {} test  {n_classes} classes  D={DIM}",
        n - n_train
    );
    println!("  embeddings: CLIP ViT-B/32  L2-normalised");

    let train_idx: Vec<usize> = (0..n_train).collect();
    let test_idx: Vec<usize> = (n_train..n).collect();

    let (mut net, m0, m1) = build_net();
    let mut kernel_class: HashMap<(usize, usize), u32> = HashMap::new();

    print!("Training ({N_EPOCHS} epochs) … ");
    train(&mut net, &ds, &train_idx, &mut kernel_class);
    println!("done");

    println!(
        "  image kernels={}  text kernels={}  edges img→txt={}  edges txt→img={}  labelled={}",
        net.kernel_count(m0),
        net.kernel_count(m1),
        net.cross_edge_count(m0, m1),
        net.cross_edge_count(m1, m0),
        kernel_class.len(),
    );

    let fwd = evaluate(&net, &ds, &test_idx, &kernel_class, m0, m1, true);
    let rev = evaluate(&net, &ds, &test_idx, &kernel_class, m1, m0, false);
    let n_m1 = net.kernel_count(m1).max(1) as f64;

    println!("\n| Metric | img→txt | txt→img | random (img→txt) |");
    println!("|--------|---------|---------|-----------------|");
    println!(
        "| R@1    | {:.3}   | {:.3}   | {:.4}           |",
        fwd.r1,
        rev.r1,
        1.0 / n_m1
    );
    println!(
        "| R@5    | {:.3}   | {:.3}   | {:.4}           |",
        fwd.r5,
        rev.r5,
        5.0 / n_m1
    );
    println!(
        "| R@10   | {:.3}   | {:.3}   | {:.4}           |",
        fwd.r10,
        rev.r10,
        10.0 / n_m1
    );
    println!(
        "| MedR   | {:.1}     | {:.1}     | {:.1}             |",
        fwd.med_r,
        rev.med_r,
        n_m1 / 2.0
    );
    println!(
        "| MRR    | {:.3}   | {:.3}   | {:.5}          |",
        fwd.mrr,
        rev.mrr,
        1.0 / n_m1
    );

    println!("\nNote: classes are coarse COCO categories (80 classes).");
    println!("Results reflect associative generalisation, not fine-grained retrieval.");
}
