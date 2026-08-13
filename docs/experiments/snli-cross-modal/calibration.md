# σ Calibration for High-Dimensional Embeddings

How to choose `sigma_0` and `theta_k` when inputs are L2-normalised unit vectors
(e.g. CLIP, sentence-transformers, any encoder with a normalisation step).

## The problem

SOKM's Gaussian kernel scores inputs as:

```
K(x, c) = exp(−‖x − c‖² / σ²)
```

At high dimensionality (D > 64), pairwise distances on the unit sphere concentrate
near their mean — all pairs look equally similar or dissimilar. A fixed `sigma_0`
cannot compensate: too wide and every input activates every kernel (no growth); too
narrow and every input is novel (unbounded growth). See `docs/theory.md` §3 for the
derivation.

This document describes two complementary approaches validated on SNLI with CLIP
ViT-B/32 text embeddings (D=512).


## Approach 1 — vMF κ estimation

For L2-normalised inputs, SOKM's Gaussian kernel is proportional to the von
Mises-Fisher (vMF) kernel with concentration parameter κ = 2/σ². The relationship
is exact:

```
K(x, c) ∝ exp(κ · xᵀc)    where κ = 2/σ²
```

This gives a theory-grounded starting point for `sigma_0`:

```
sigma_0 = sqrt(2 / κ̂)
```

where κ̂ is estimated from the data using the ML estimator (Banerjee et al. 2005,
Eq 7):

```
r̄ = ‖ mean(xᵢ) ‖          (mean resultant length, per class)
κ̂ = r̄(D − r̄²) / (1 − r̄²)
```

`prepare_snli.py --pca D` prints this estimate automatically after projection.

### Caveat: κ is a starting point, not a prescription

The vMF κ hint gives a geometrically motivated `sigma_0`. It does not account for
the novelty gate dynamics — the actual intra/inter score separation at that σ must
be verified empirically. On SNLI at D=32, κ̂ ≈ 3.6 suggests `sigma_0 ≈ 0.74`, but
score diagnostics show `sigma_0 = 0.5` has a 41× intra/inter ratio vs 6.5× at 0.74.
Use the κ hint to narrow the search range, then confirm with a score diagnostic.

### `theta_k` coupling

The constant `exp(−2/σ²)` is absorbed into the effective scale of kernel scores.
When `sigma_0` changes, `theta_k` must be re-derived from the score distribution,
not scaled from a prior value. The coupling formula:

```
theta_k_new = theta_k_old × exp(−2/sigma_new²) / exp(−2/sigma_old²)
```

is only valid within the same dimensionality. Across dimensionalities (e.g. D=512
→ D=32) the formula does not transfer — derive `theta_k` fresh from the score
diagnostic at the target D.


## Approach 2 — PCA projection

Project embeddings to a lower-dimensional subspace before feeding to SOKM. This
restores tractable geometry without discarding the spherical structure.

**Protocol:**

1. Fit PCA jointly on all embeddings (all modalities together).
2. Project to target D (32 is a practical default for CLIP text).
3. Re-normalise (L2) after projection — mandatory to stay on the sphere.
4. Re-derive `sigma_0` from the score diagnostic at the projected dimension.

Joint fit is required for multi-modal networks: per-modality PCA produces
incompatible subspaces and breaks cross-edge geometry.

Re-normalisation after step 3 is not optional. PCA projects onto a flat subspace,
moving points off the sphere. Skipping it invalidates the vMF connection.

**`prepare_snli.py` usage:**

```bash
uv run prepare_snli.py --n 1000 --pca 32
```

Prints the κ hint and writes `dim=32` in the binary header. `eval_snli.rs` reads
`dim` dynamically — no Rust changes needed.


## Score diagnostic

Before fixing `sigma_0` and `theta_k`, measure the intra/inter score separation:

- **intra score**: `K(xᵢ, hᵢ)` — same-pair kernel score (premise i vs hypothesis i)
- **inter score**: `K(xᵢ, hⱼ)` — cross-pair kernel score (premise i vs random hypothesis j)

Choose `sigma_0` to maximise the ratio. Choose `theta_k` to sit between the inter
mean and the intra mean.

### SNLI results (1000 pairs, CLIP ViT-B/32)

**D=512 (raw embeddings):**

```
sigma   intra   inter   ratio
0.1     0.003   0.000   3101    (scores too small — novelty gate always fires)
0.3     0.035   0.001     32
0.5     0.170   0.048    3.6    ← best usable separation
1.0     0.574   0.429    1.3
```

**D=32 (PCA-projected, re-normalised):**

```
sigma   intra   inter   ratio
0.50    0.079   0.002    41     ← best separation
0.74    0.202   0.031     6.5   (vMF κ hint — suboptimal here)
1.00    0.359   0.133     2.7
```

At D=32, the ratio improves from 3.6× to 41× at `sigma=0.5`. The absolute intra
score drops (0.17 → 0.08) but the inter score drops more (0.048 → 0.002), giving
much cleaner novelty gate behaviour.


## Empirical results on SNLI

Config: `sigma_0=0.5`, `require_class_match=true`, 5 epochs, 1000 pairs.

| Run | D | theta_k | sigma_lr | premise kernels | hyp kernels | MRR (p→h) |
|-----|---|---------|----------|-----------------|-------------|-----------|
| Fixed σ      | 512 | 0.10 | — | 129 | 88  | 0.518 |
| Adaptive σ   | 512 | 0.10 | 0.1 | 15 | 4   | 0.623 |
| Fixed σ      |  32 | 0.04 | — | 127 | 159 | 0.503 |
| Adaptive σ   |  32 | 0.04 | 0.1 | 14 | 10  | 0.569 |

**Key findings:**

- Adaptive σ is the effective lever: reduces kernel count 8–22× regardless of D.
- PCA improves the intra/inter ratio (3.6× → 41×) but does not lift MRR.
- R@1 ≈ 0.50 across all runs — this is the class overlap ceiling in CLIP space
  (entailment cos≈0.748, contradiction cos≈0.648), not a SOKM configuration issue.
- The vMF κ hint (`sigma_0≈0.74`) is geometrically motivated but empirically
  suboptimal here — score diagnostics take precedence.


## References

- Banerjee et al. (2005) — "Clustering on the Unit Hypersphere using von
  Mises-Fisher Distributions" — JMLR 6
- Mardia & Jupp (2000) — *Directional Statistics*, Wiley — vMF distribution §9
- `docs/theory.md` §3 — full derivation of the vMF connection and concentration
  of measure at high D
