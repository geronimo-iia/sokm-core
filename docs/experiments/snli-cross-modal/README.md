# SNLI Cross-Modal Retrieval

Evaluates `sokm-multimodal` cross-modal associative memory on premise-hypothesis
pairs from the Stanford Natural Language Inference corpus, using CLIP ViT-B/32
text embeddings.

Two configurations are compared: raw D=512 embeddings and PCA-projected D=32
embeddings. Within each, fixed σ and adaptive σ (B31) are benchmarked.

## Task

A `ModalNetwork` with two modalities (premise, hypothesis) is trained on 70% of
SNLI pairs. Each pair carries a semantic relation label: entailment (0) or
contradiction (1). Neutral and unlabelled pairs are skipped.

After training, the network is evaluated on the remaining 30%: given a premise
embedding, retrieve the correct hypothesis kernel via learned cross-modal Hebbian
edges, and vice versa.

Metrics: R@K, MedR, MRR — same protocol as `eval_cross_modal.rs`.

## How to run

**Step 1 — prepare embeddings:**

```bash
cd docs/experiments/snli-cross-modal

# D=512 baseline
uv run prepare_snli.py --out snli_embeddings.bin --n 1000

# D=32 PCA variant — prints vMF κ calibration hints
uv run prepare_snli.py --out snli_embeddings.bin --n 1000 --pca 32
```

Streams SNLI from HuggingFace — no full dataset download. Encodes with CLIP
ViT-B/32 text encoder. With `--pca 32`: fits joint PCA on all embeddings,
projects to D=32, re-normalises (L2), writes `dim=32` in the binary header.

**Step 2 — run the evaluation:**

```bash
cp eval_snli.rs ../../../crates/sokm-multimodal/examples/eval_snli.rs
cargo run -p sokm-multimodal --example eval_snli --release -- \
    docs/experiments/snli-cross-modal/snli_embeddings.bin
```

`eval_snli.rs` reads `dim` from the header and selects the appropriate config
automatically. If `snli_embeddings.bin` is not found, the program exits cleanly.

## Config

Config is derived from score diagnostics — see `calibration.md` for the full
methodology. `theta_k` is chosen to sit between the inter-pair and intra-pair
mean kernel scores at the target dimensionality.

| D | `sigma_0` | `theta_k` | intra score | inter score | ratio |
|---|-----------|-----------|-------------|-------------|-------|
| 512 | 0.5 | 0.10 | 0.170 | 0.048 | 3.6× |
| 32  | 0.5 | 0.04 | 0.079 | 0.002 | 41×  |

PCA improves the intra/inter ratio 11× but does not change `sigma_0` — `sigma=0.5`
is optimal at both dimensionalities for this dataset.

## Results

1000 pairs · 5 epochs · `require_class_match=true` · `sigma_0=0.5`

| Run | D | `theta_k` | `sigma_lr` | premise kernels | hyp kernels | MRR p→h | MRR h→p |
|-----|---|-----------|------------|-----------------|-------------|---------|---------|
| Fixed σ    | 512 | 0.10 | —   | 129 | 88  | 0.518 | 0.504 |
| Adaptive σ | 512 | 0.10 | 0.1 |  15 |  4  | 0.623 | 0.603 |
| Fixed σ    |  32 | 0.04 | —   | 127 | 159 | 0.503 | 0.596 |
| Adaptive σ |  32 | 0.04 | 0.1 |  14 |  10 | 0.569 | 0.603 |

### D=512 — adaptive σ detail

```
premise kernels=15  hypothesis kernels=4  edges p→h=34  edges h→p=34
```

| Metric | p→h   | h→p   | random |
|--------|-------|-------|--------|
| R@1    | 0.497 | 0.503 | 0.250  |
| R@5    | 1.000 | 1.000 | 1.000  |
| R@10   | 1.000 | 1.000 | 1.000  |
| MedR   | 4.0   | 1.0   | 2.0    |
| MRR    | 0.623 | 0.603 | 0.250  |

### D=32 — adaptive σ detail

```
premise kernels=14  hypothesis kernels=10  edges p→h=76  edges h→p=76
```

| Metric | p→h   | h→p   | random |
|--------|-------|-------|--------|
| R@1    | 0.497 | 0.503 | 0.100  |
| R@5    | 0.497 | 1.000 | 0.500  |
| R@10   | 1.000 | 1.000 | 1.000  |
| MedR   | 7.0   | 1.0   | 5.0    |
| MRR    | 0.569 | 0.603 | 0.100  |

## Interpretation

**Adaptive σ is the effective lever.** It reduces kernel count 8–22× regardless
of dimensionality (129→15 at D=512, 127→14 at D=32). Fixed σ over-segments at
both dimensionalities because a single global bandwidth cannot adapt to local
cluster density.

**PCA improves geometry, not MRR.** Projecting to D=32 raises the intra/inter
score ratio from 3.6× to 41× and reduces file size from 4 MB to 0.2 MB. It does
not lift MRR because the bottleneck is class overlap in CLIP space, not
dimensionality.

**R@1 ≈ 0.50 is a representation ceiling.** Entailment (cos≈0.748) and
contradiction (cos≈0.648) are not cleanly separable in CLIP text embedding space
on SNLI. The network correctly identifies the class but cannot consistently rank
the right kernel first within a class. This is a property of the encoder, not
SOKM.

**vMF κ hint is a starting point.** At D=32, κ̂ ≈ 3.6 suggests `sigma_0 ≈ 0.74`,
but score diagnostics show `sigma_0 = 0.5` has a 41× ratio vs 6.5× at 0.74.
The κ hint narrows the search range; score diagnostics determine the final value.
See `calibration.md` for the full methodology.

## Files

| File | Description |
|------|-------------|
| `prepare_snli.py` | Stream SNLI, encode with CLIP, optionally project via PCA, write binary |
| `eval_snli.rs` | Rust evaluation — copy to `crates/sokm-multimodal/examples/` to run |
| `calibration.md` | σ calibration methodology: vMF κ estimation, score diagnostics, PCA protocol |
| `snli_embeddings.bin` | Generated binary — not committed |
