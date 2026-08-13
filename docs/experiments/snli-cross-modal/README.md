# SNLI Cross-Modal Retrieval

Evaluates sokm-multimodal's cross-modal associative memory on premise-hypothesis
pairs from the Stanford Natural Language Inference corpus, using CLIP ViT-B/32
text embeddings (D=512, L2-normalised).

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

**Step 1 — prepare embeddings (once):**

```bash
cd docs/experiments/snli-cross-modal
uv run prepare_snli.py --out snli_embeddings.bin --n 1000
```

Streams SNLI from HuggingFace — no full dataset download. Encodes premise and
hypothesis with CLIP ViT-B/32 text encoder. Writes `snli_embeddings.bin` (~4 MB
for 1000 pairs). GPU used automatically if available.

**Step 2 — run the evaluation:**

```bash
cp eval_snli.rs ../../../crates/sokm-multimodal/examples/eval_snli.rs
cargo run -p sokm-multimodal --example eval_snli -- \
    docs/experiments/snli-cross-modal/snli_embeddings.bin
```

If `snli_embeddings.bin` is not found, the program exits cleanly — does not fail CI.

## Config

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `sigma_0` | 0.5 | Best intra/inter score separation at D=512 — see diagnostic below |
| `theta_k` | 0.10 | Sits between inter-score (0.048) and intra-score (0.170) at sigma=0.5 |
| `require_class_match` | true | Cross edges form only between same-relation kernels |
| epochs | 5 | Sufficient for Hebbian consolidation at 2 classes |

**Note on config at D=512:** `docs/theory.md` §2 establishes the σ/θ_k capacity
curve for D=8 only. At D=512, pairwise distances concentrate and the table does
not apply. Config was derived empirically from the embedding statistics below.

### Embedding diagnostic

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

`sigma=0.5` is the only value with meaningful intra/inter separation.
Absolute scores are low (0.17 intra) — the novelty gate fires frequently,
leading to over-segmentation (~100+ kernels for 2 classes). This is the
fundamental D=512 limitation: fixed-σ Gaussian kernels cannot discriminate
well at high dimensionality without prior dimensionality reduction.

## Results

Run with `sigma_0=0.5, theta_k=0.10`, 1000 pairs, 5 epochs. Two runs: fixed σ vs adaptive σ (α=0.1).

### Fixed σ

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

### Adaptive σ (α=0.1)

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

Kernel count dropped from 129/88 to 15/4 — adaptive σ consolidates aggressively.
R@5=1.000 because all 4 hypothesis kernels fit within the top-5 recall window.
R@1≈0.50 reflects the class overlap in CLIP space (entailment cos≈0.748,
contradiction cos≈0.648) — the network finds the right class but cannot
consistently rank the correct kernel first within a class.

## Interpretation

R@1 ≈ 0.50 with 88–129 kernels for 2 classes indicates over-segmentation —
the network grows a new kernel for most inputs because Gaussian scores at
D=512 are too low to activate existing kernels reliably.

This is expected behaviour, not a bug. It confirms the D=512 limitation
documented in `docs/theory.md` §2: fixed-σ Gaussian kernels require
dimensionality reduction before SOKM can operate discriminatively at this
scale. The experiment validates the full pipeline (data prep → embedding →
binary format → Rust eval → metrics) and establishes a concrete baseline.

**What would improve results:**
- Adaptive per-kernel σ (Hoya §3.4)
- PCA projection (D=512 → D=32) before feeding embeddings to SOKM — see below
- A dataset with tighter intra-class clustering in embedding space

## Planned follow-up: PCA projection

PCA (Principal Component Analysis) finds the directions of maximum variance in the
embedding data and projects onto the top-K of them. At D=512, most meaningful
variation in CLIP text embeddings lives in a much lower-dimensional subspace — the
remaining dimensions are noise or pre-training redundancy. Projecting to D=32 restores
the geometry that SOKM's Gaussian kernel needs to discriminate.

The two improvements are complementary:
- **Adaptive σ** calibrates kernel bandwidth to local density — correct regardless of D
- **PCA** restores tractable geometry — prerequisite for SOKM to work well at D > 32

**To run the PCA variant:**

Add `--pca 32` to `prepare_snli.py` (not yet implemented). The script would:
1. Fit PCA on all premise + hypothesis embeddings jointly
2. Project both to D=32
3. Re-normalise (L2) after projection
4. Write `dim=32` in the binary header

`eval_snli.rs` reads `dim` from the header dynamically — no Rust changes needed.

Expected outcome: kernel count should drop from ~100+ to ~2–5 per class, and R@1
should rise significantly above the random baseline. The capacity curve in
`docs/theory.md` §2 applies at D=32 (within the D=8 extrapolation range).

## Files

| File | Description |
|------|-------------|
| `prepare_snli.py` | Stream SNLI, compute CLIP text embeddings, write `snli_embeddings.bin` |
| `eval_snli.rs` | Rust evaluation — copy to `crates/sokm-multimodal/examples/` to run via cargo |
| `snli_embeddings.bin` | Generated binary — not committed (see `.gitignore`) |
