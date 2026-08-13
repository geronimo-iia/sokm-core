# SNLI Cross-Modal Retrieval

Evaluates sokm-multimodal's cross-modal associative memory on premise-hypothesis
pairs from the Stanford Natural Language Inference corpus, using CLIP ViT-B/32
text embeddings (D=512 or D=32 via PCA, L2-normalised).

## What this measures

A `ModalNetwork` with two modalities (premise, hypothesis) is trained on 70% of
SNLI pairs. Each pair is presented with its semantic relation as the class label:
entailment (0) or contradiction (1). Neutral and unlabelled pairs are skipped.

After training, the network is evaluated on the remaining 30%: given a premise
embedding, retrieve the correct hypothesis kernel (and vice versa) via learned
cross-modal Hebbian edges.

Metrics: R@K, MedR, MRR — same protocol as the synthetic benchmark in
`eval_cross_modal.rs`, directly comparable.

This is a 2-class retrieval task. It tests whether cross-modal Hebbian binding
generalises within a semantic relation type across unseen pairs.

## How to run

**Step 1 — prepare embeddings:**

```bash
cd docs/experiments/snli-cross-modal

# D=512 baseline
uv run prepare_snli.py --out snli_embeddings.bin --n 1000

# D=32 PCA variant (prints vMF κ calibration hints)
uv run prepare_snli.py --out snli_embeddings.bin --n 1000 --pca 32
```

Streams SNLI from HuggingFace — no full dataset download. Encodes premise and
hypothesis with CLIP ViT-B/32 text encoder. GPU used automatically if available.
With `--pca 32`: fits joint PCA on all embeddings, projects to D=32, re-normalises
(L2), writes `dim=32` in the header, prints per-class vMF κ hints.

**Step 2 — run the evaluation:**

```bash
cp eval_snli.rs ../../../crates/sokm-multimodal/examples/eval_snli.rs
cargo run -p sokm-multimodal --example eval_snli -- \
    docs/experiments/snli-cross-modal/snli_embeddings.bin
```

If `snli_embeddings.bin` is not found, the program exits cleanly — does not fail CI.

## Config

### D=512 (baseline)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `sigma_0` | 0.5 | Best intra/inter score separation at D=512 — see diagnostic below |
| `theta_k` | 0.10 | Sits between inter-score (0.048) and intra-score (0.170) at sigma=0.5 |
| `require_class_match` | true | Cross edges form only between same-relation kernels |
| epochs | 5 | Sufficient for Hebbian consolidation at 2 classes |

### D=32 (PCA variant)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `sigma_0` | 0.5 | Best intra/inter ratio at D=32 (ratio=41 vs ratio=6.5 at sigma=0.74) |
| `theta_k` | 0.04 | Sits between inter-score (0.002) and intra-score (0.079) at sigma=0.5, D=32 |
| `require_class_match` | true | Same as D=512 |
| epochs | 5 | Same as D=512 |

**Note:** vMF κ̂≈3.6 at D=32 suggests `sigma_0=sqrt(2/3.6)≈0.74`, but empirical
score diagnostics show `sigma=0.5` has a 41× intra/inter ratio vs 6.5× at sigma=0.74.
The vMF κ hint is a starting point, not a prescription — score diagnostics override it.

### Embedding diagnostic — D=512

Measured on 1000 SNLI pairs with CLIP ViT-B/32 text encoder (L2-normalised):

```
Same-pair cosine similarity:  mean=0.698  std=0.161
Cross-pair cosine similarity: mean=0.561  std=0.129
Class 0 (entailment,    500 pairs): mean=0.748
Class 1 (contradiction, 500 pairs): mean=0.648

sigma   intra_score  inter_score  ratio
0.1     0.0031       0.0000       3101
0.3     0.0345       0.0011       32
0.5     0.1697       0.0478       3.55   ← best separation
1.0     0.5741       0.4289       1.34
2.0     0.8626       0.8044       1.07
```

`sigma=0.5` is the only value with meaningful intra/inter separation at D=512.
Absolute scores are low (0.17 intra) — the novelty gate fires frequently,
leading to over-segmentation (~100+ kernels for 2 classes).

### Embedding diagnostic — D=32 (PCA-projected, re-normalised)

```
vMF calibration hints (per class, Banerjee 2005 Eq 7):
  class           r̄     kappa   sigma_0   theta_k (coupled hint)
  entailment    0.113    3.65    0.7404    7.76  (hint invalid across dims)
  contradiction 0.107    3.47    0.7588    9.25  (hint invalid across dims)

Score diagnostic (1000 pairs, D=32):
  sigma   intra_score  inter_score  ratio
  0.50    0.079        0.002        41     ← best separation
  0.74    0.202        0.031         6.5
  1.00    0.359        0.133         2.7
```

At D=32, `sigma=0.5` has a 41× intra/inter ratio — far better than D=512 (3.55×).
The vMF κ hint (`sigma_0≈0.74`) is less discriminative than the empirically optimal
`sigma=0.5`. The theta_k coupling formula does not transfer across dimensionalities
(the absorbed constant `exp(-2/σ²)` changes the scale entirely).

## Results

All runs: 1000 pairs, 5 epochs, `require_class_match=true`.

### D=512 — fixed σ (`sigma_0=0.5, theta_k=0.10`)

```
premise kernels=129  hypothesis kernels=88  edges p→h=5736  edges h→p=5736
```

| Metric | p→h   | h→p   | random (p→h) |
|--------|-------|-------|-------------|
| R@1    | 0.507 | 0.497 | 0.011       |
| R@5    | 0.507 | 0.497 | 0.057       |
| R@10   | 0.507 | 0.497 | 0.114       |
| MedR   | 1.0   | 68.0  | 44.0        |
| MRR    | 0.518 | 0.504 | 0.011       |

### D=512 — adaptive σ (`sigma_0=0.5, theta_k=0.10, alpha=0.1`)

```
premise kernels=15  hypothesis kernels=4  edges p→h=34  edges h→p=34
```

| Metric | p→h   | h→p   | random (p→h) |
|--------|-------|-------|-------------|
| R@1    | 0.497 | 0.503 | 0.250       |
| R@5    | 1.000 | 1.000 | 1.000       |
| R@10   | 1.000 | 1.000 | 1.000       |
| MedR   | 4.0   | 1.0   | 2.0         |
| MRR    | 0.623 | 0.603 | 0.250       |

### D=32 — fixed σ (`sigma_0=0.5, theta_k=0.04`)

```
premise kernels=127  hypothesis kernels=159  edges p→h=10157  edges h→p=10157
```

| Metric | p→h   | h→p   | random (p→h) |
|--------|-------|-------|-------------|
| R@1    | 0.497 | 0.590 | 0.006       |
| R@5    | 0.497 | 0.590 | 0.031       |
| R@10   | 0.497 | 0.590 | 0.063       |
| MedR   | 75.0  | 1.0   | 79.5        |
| MRR    | 0.503 | 0.596 | 0.006       |

### D=32 — adaptive σ (`sigma_0=0.5, theta_k=0.04, alpha=0.1`)

```
premise kernels=14  hypothesis kernels=10  edges p→h=76  edges h→p=76
```

| Metric | p→h   | h→p   | random (p→h) |
|--------|-------|-------|-------------|
| R@1    | 0.497 | 0.503 | 0.100       |
| R@5    | 0.497 | 1.000 | 0.500       |
| R@10   | 1.000 | 1.000 | 1.000       |
| MedR   | 7.0   | 1.0   | 5.0         |
| MRR    | 0.569 | 0.603 | 0.100       |

## Interpretation

**D=512 fixed σ:** 129/88 kernels for 2 classes — severe over-segmentation from
concentration of measure. R@1≈0.50 is near-random.

**D=512 adaptive σ:** Kernel count collapses to 15/4. R@5=1.000 (all 4 hypothesis
kernels fit in top-5). R@1≈0.50 is the class overlap ceiling in CLIP space —
entailment (cos≈0.748) and contradiction (cos≈0.648) are not cleanly separable.

**D=32 fixed σ:** Still 127/159 kernels — PCA alone does not fix over-segmentation
without adaptive σ. `theta_k=0.04` is tighter than D=512's 0.10 but the intra-score
mean (0.079) is still low enough that most inputs trigger growth.

**D=32 adaptive σ:** 14/10 kernels, MRR=0.569/0.603. Comparable to D=512 adaptive σ
(MRR=0.623/0.603) — PCA did not improve MRR meaningfully. The bottleneck is class
overlap in CLIP space, not dimensionality. Both D=512 and D=32 adaptive σ converge
to the same R@1≈0.50 ceiling.

**Conclusion:** The R@1≈0.50 ceiling is a CLIP representation limit for this task,
not a SOKM configuration issue. Adaptive σ (B31) is the effective lever — it reduces
kernel count 8–22× regardless of dimensionality. PCA reduces file size (4 MB → 0.2 MB)
and improves the intra/inter score ratio (3.55× → 41×) but does not lift R@1 because
the class boundary is not recoverable from the top-32 PCA components of CLIP text
embeddings on SNLI.

## Files

| File | Description |
|------|-------------|
| `prepare_snli.py` | Stream SNLI, compute CLIP text embeddings, write `snli_embeddings.bin` |
| `eval_snli.rs` | Rust evaluation — copy to `crates/sokm-multimodal/examples/` to run via cargo |
| `snli_embeddings.bin` | Generated binary — not committed (see `.gitignore`) |
