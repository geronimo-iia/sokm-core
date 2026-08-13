# Theoretical Foundations

Theoretical analyses of sokm's algorithmic properties. Each section answers a
specific question about correctness, capacity, or parameter selection. Practical
guidance comes first; derivations and caveats follow.


## 1. Growth Rule — Approximation Error Bound

**Question:** What does setting `theta_k` to a specific value guarantee about
the quality of the learned kernel set, and how many kernels will result?

### Practical guidance

```
Approximation error ≤ O(theta_k)     [RKHS norm]
Kernel count        ≤ O(1/theta_k²)  [worst case]
```

Set `theta_k` based on the approximation quality you need, not by trial and
error. Lower `theta_k` → finer approximation, more kernels. Higher `theta_k` →
coarser approximation, fewer kernels.

`p1_kernel` interacts with this bound: aggressive extinction (small `p1_kernel`)
reduces the steady-state kernel count B below the O(1/`theta_k`²) ceiling,
trading memory for potential re-insertion cost when removed patterns recur.

**p1_kernel selection:**

| `p1_kernel` (ticks) | Estimated B (steady-state) | B relative to ceiling |
|---|---|---|
| 100 | ~20–50 | well below — aggressive pruning |
| 1 000 | ~50–200 | moderate pruning |
| 10 000 | ~200–800 | near ceiling for typical `theta_k` |
| `u64::MAX` (disabled) | converges if input space finite; unbounded otherwise | at ceiling or above |

*Estimated B values are plausible estimates, not measurements. EV-2 (bench
harness) must validate them before use in production tuning.*

- **Conservative** (`p1_kernel = 10 000`): full approximation quality, higher
  memory. Use for short streams or when recall quality is the priority.
- **Aggressive** (`p1_kernel = 500`): lower memory, risk of re-insertion on
  recurring patterns with long gaps. Use for long streams with memory constraints.
- **Disabled** (`p1_kernel = u64::MAX`): safe only when the input distribution
  is known to be finite and bounded — kernel count then converges naturally.
  On open-ended streams, disabling causes unbounded growth.

For long streams (T > 100 000): keep `p1_kernel` ≤ 1 000 to prevent B from
growing proportionally with stream length.

### Theoretical framework

sokm is unsupervised. The Forgetron bound O(√(T·B)) counts classification
mistakes over T supervised rounds — inapplicable here. There is no correct label
to be wrong about on each tick.

The correct framework is **RKHS approximation error** from the sparse online
Gaussian process literature. Csató & Opper 2002 and Engel et al. 2004 prove
that a novelty-gated insertion strategy with threshold ε achieves:

- approximation error O(ε) in the RKHS norm
- support set size bounded by O(1/ε²)

In sokm terms, `theta_k` plays the role of ε. The kernel set is a sparse
approximation of the full kernel machine over the input distribution, with
approximation quality controlled directly by `theta_k`.

Kivinen, Smola & Williamson 2004 establish the broader framework: the optimal
online predictor at time T is a linear combination of kernel evaluations at all
T seen inputs (representer theorem). A fixed-size model cannot optimally
represent an unbounded input stream — kernel growth is theoretically necessary,
not a design choice.

### Forgetron analogy (extinction mechanism)

The Forgetron (Dekel et al. 2008) is a budget kernel perceptron that removes the
lowest-weight support vector when the budget is exceeded. This is an analogy for
sokm's extinction rule, not a proof.

| Forgetron concept | sokm equivalent |
|---|---|
| Budget B | Steady-state kernel count, controlled by `p1_kernel` |
| Support vector removal | Extinction: kernels inactive for `p1_kernel` ticks dropped |
| Insertion criterion | Novelty gate: `score < theta_k` → insert |

B in sokm is not a hard cap. It is the steady-state reached when insertion rate
(novelty) equals extinction rate (inactivity).

### Caveats

1. **Estimates unvalidated.** The estimated B column requires bench
   harness to replace with measurements. Extinction mechanism sensitivity
   adds a further complication: importance-weighted extinction can reduce
   steady-state kernel count dramatically depending on threshold calibration
   — a threshold that removes 70% of kernels in one modality is not
   equivalent to a conservative `p1_kernel` setting even if both produce
   the same nominal B. Measurements must specify which extinction mode was
   active.

2. **Forgetron is analogy, not proof.** The Forgetron's O(√(T·B)) bound is a
   supervised classification result and cannot be cited for sokm.

3. **Open question: retrieval quality bound under Hebbian dynamics.** The RKHS
   bound characterises geometric coverage of the kernel set — how well the
   kernels span the input distribution. It does not bound associative retrieval
   quality. sokm's Hebbian edge strengthening changes kernel influence
   post-insertion; two kernel sets with identical geometric coverage can have
   very different retrieval quality depending on which edges were trained. A
   formal retrieval quality bound for sokm would require extending sparse GP
   approximation theory to account for post-insertion weight dynamics. This is
   an open research question.

   **Empirical data point:** on a 10-class synthetic task (D=8, σ_cluster=0.2,
   700 training pairs × 10 epochs), R@1=0.963 in both retrieval directions.
   This is a lower bound on achievable retrieval quality for this configuration,
   not a formal bound. See `examples/eval_cross_modal.rs` and
   `docs/benchmarks.md` §"Cross-Modal Retrieval Benchmark".

4. **`theta_k`, `p1_kernel`, and `importance_threshold` interact.** Lower
   `theta_k` → more insertions → higher B for the same extinction settings.
   `importance_threshold` adds a third axis: it can remove kernels that
   `p1_kernel` would retain (low activation count despite recent activity)
   and retain kernels that `p1_kernel` would remove (high structural
   importance despite inactivity). To target a specific B, all three
   parameters must be tuned jointly.

### References

- Csató & Opper 2002 — "Sparse On-Line Gaussian Processes" — Neural Computation 14(3)
- Engel, Mannor & Meir 2004 — "The Kernel Recursive Least Squares Algorithm" — IEEE TSP 52(8)
- Kivinen, Smola & Williamson 2004 — "Online Learning with Kernels" — IEEE TSP 52(8) — DOI: https://doi.org/10.1109/TSP.2004.830991
- Dekel, Shalev-Shwartz & Singer 2008 — "The Forgetron" (analogy only) — arXiv cs/0512039


## 2. Kernel Capacity Curve — σ / θ_k Empirical Bounds

**Question:** For a fixed input dimension D, how many distinct patterns can sokm
store and recall (R@1 > 0.90) as a function of `sigma_0` and `theta_k`?

**Experiment:** `examples/capacity_experiment.rs` — D=8, unit-sphere patterns,
binary search over N ∈ [1, 512]. `512+` means the search ceiling was hit; true
capacity in those regimes is unknown but exceeds 512.

### Results

| σ    | θ_k=0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 |
|------|----------|------|------|------|------|------|------|------|
| 0.1  | 50       | 50   | 50   | 50   | 50   | 50   | 50   | 50   |
| 0.2  | 50       | 50   | 50   | 50   | 50   | 50   | 50   | 50   |
| 0.3  | 53       | 50   | 50   | 51   | 50   | 50   | 50   | 50   |
| 0.4  | 80       | 57   | 54   | 51   | 50   | 51   | 50   | 50   |
| 0.5  | 512+     | 512+ | 63   | 64   | 54   | 51   | 50   | 50   |
| 0.6  | 512+     | 512+ | 512+ | 512+ | 78   | 55   | 52   | 52   |
| 0.7  | 512+     | 512+ | 512+ | 512+ | 512+ | 512+ | 69   | 55   |
| 0.8  | 512+     | 512+ | 512+ | 512+ | 512+ | 512+ | 512+ | 63   |
| 0.9  | 512+     | 512+ | 512+ | 512+ | 512+ | 512+ | 512+ | 442  |
| 1.0  | 512+     | 512+ | 512+ | 512+ | 512+ | 512+ | 512+ | 512+ |

### Key findings

**σ is the dominant lever.** Capacity is near-zero for σ ≤ 0.3 regardless of
`theta_k`. Phase transition between σ=0.4 and σ=0.5 at low `theta_k`. For
σ ≥ 0.7 capacity exceeds 512 across most of the `theta_k` range.

**`theta_k` controls the recall/growth tradeoff, not raw capacity.** Lower
`theta_k` admits more patterns before growing a new kernel (wider acceptance
zone). At σ=0.6: `theta_k`=0.20 → 512+, `theta_k`=0.25 → 78, `theta_k`=0.50
→ 52. Stepping `theta_k` from 0.25 to 0.20 unlocks unbounded recall; above
0.25 capacity collapses to ~50.

**The narrow-σ collapse is geometric.** At σ=0.1–0.2, `gaussian(x, c, σ)`
decays to ≈0 within ‖x−c‖ ≈ 0.2. On D=8 unit sphere, nearest-neighbour
distance for N random points is ~0.7–1.1. Every pattern forces a new kernel
and each kernel covers only itself — recall is purely geometric overlap, which
is essentially zero for distinct points at σ=0.1. Max_N=50 in that regime
reflects the binary search floor, not a true capacity.

**Default config (σ=1.0, θ_k=0.1) is near-unbounded at D=8.** Kernels are
wide enough to cover large arcs of the unit sphere — every pattern activates
every nearby kernel above threshold. This maximises recall but minimises
discrimination between similar patterns.

### Recommended `KernelConfig` defaults by use case

| Use case | `sigma_0` | `theta_k` | Rationale |
|---|---|---|---|
| Current default (keep) | 1.0 | 0.1 | Near-unbounded capacity; fine for low-D classification |
| Discriminative memory (D=8) | 0.5–0.6 | 0.10–0.15 | 512+ capacity, meaningful kernel boundaries |
| Compact representation | 0.6 | 0.20 | 512+ capacity, tighter `theta_k` keeps kernel count lower |
| High-precision recall | 0.7 | 0.25 | 512+ capacity, good σ/θ_k balance |

### merge_similar as capacity management

When the kernel count approaches saturation (many kernels, shrinking inter-kernel distances),
`merge_similar` is the practical response. Kernels whose centroids are within `threshold` of
each other cover overlapping regions — merging them recovers capacity without discarding
learned associations.

Threshold selection from this table: pick a `(sigma_0, theta_k)` pair, then set
`threshold = sigma_0 * sqrt(-2 * ln(f))` for an overlap fraction `f ∈ (0, 1)`.
Conservative starting point: `threshold = theta_k`. This merges only pairs whose
Gaussian response already exceeds the growth threshold — a safe floor that avoids
merging discriminatively distinct kernels.

Call `maintain()` (not `tick()`) to trigger the merge scan. See `docs/algorithm.md` §12–13
and `docs/configuration.md` for `MergeSimilarConfig`.

### Caveats

1. **D=8 only.** As D grows, nearest-neighbour distances concentrate and a
   fixed σ becomes too wide or too narrow. For D > 32, adaptive σ per kernel
   (Hoya §3.4 σ update rule) is the correct lever, not `theta_k`.

2. **Search ceiling = 512.** Rows showing `512+` are unbounded — true max_N
   could be 10× higher. Re-run `examples/capacity_experiment.rs` with a higher
   ceiling and multiple random seeds to characterise those regimes.

3. **Hebbian dynamics not modelled.** The experiment measures geometric
   capacity (can the kernel set cover N patterns?) not associative retrieval
   quality after Hebbian training. See open question in §1.3 above.

   **Cross-modal retrieval benchmark:** training on 10-class Gaussian clusters
   at `(sigma_0=0.5, theta_k=0.15)` grew 64–65 kernels per modality for 10
   classes — at the capacity=63 ceiling from the table above. The network grew
   ~6–7 kernels per class, not 1. Sub-class variation in the Gaussian clusters
   drives kernel count above the class count: the capacity table measures
   geometric coverage, not semantic granularity. R@1=0.963 confirms correct
   cross-edge structure despite more kernels than classes. See
   `examples/eval_cross_modal.rs` and `docs/benchmarks.md`
   §"Cross-Modal Retrieval Benchmark" for full results.


## 3. SOKM on the Hypersphere — vMF Connection and High-D Calibration

**Question:** How should `sigma_0` and `theta_k` be calibrated when inputs are
L2-normalised unit vectors (e.g. CLIP embeddings), and why does fixed `sigma_0`
fail at high dimensionality?

### Practical guidance

For L2-normalised inputs, derive `sigma_0` from the von Mises-Fisher concentration
parameter κ of your data rather than tuning by hand:

```
sigma_0 = sqrt(2 / κ)
```

Estimate κ by fitting a vMF to a representative sample of each class using the ML
estimator (Banerjee et al. 2005, Eq 7):

```
r̄ = ‖ mean(xᵢ) ‖          (mean resultant length, per class)
κ̂ = r̄(D − r̄²) / (1 − r̄²)
```

The κ hint is a starting point, not a prescription. Verify with a score diagnostic
(measure intra/inter kernel score ratio across candidate σ values) and choose the σ
that maximises the ratio. On SNLI with CLIP ViT-B/32 at D=32, κ̂ ≈ 3.6 suggests
`sigma_0 ≈ 0.74`, but `sigma_0 = 0.5` has a 41× intra/inter ratio vs 6.5× at 0.74.

Enable adaptive σ (`sigma_lr: Some(α)`) so kernels self-calibrate from this starting
point. For intrinsic dimensionality estimation before choosing a projection target D,
use TwoNN (Facco et al. 2017) or Fisher separability (Albergante et al. 2019).
For CLIP embeddings the intrinsic dimension is typically 20–50, not 512.

### The vMF connection

SOKM's Gaussian kernel on L2-normalised unit vectors is proportional to the
von Mises-Fisher (vMF) kernel. For unit vectors `x`, `c` (‖x‖ = ‖c‖ = 1):

```
‖x − c‖² = 2(1 − xᵀc)
```

Substituting into the Gaussian kernel:

```
K(x, c) = exp(−‖x − c‖² / σ²)
         = exp(−2(1 − xᵀc) / σ²)
         = exp(2xᵀc / σ²) · exp(−2/σ²)
```

The factor `exp(−2/σ²)` is a constant (independent of x). So:

```
K(x, c) ∝ exp(κ · xᵀc)    where κ = 2/σ²
```

This is exactly the vMF kernel with concentration parameter κ and mean direction c.
SOKM is implicitly performing vMF-style scoring on normalised inputs — σ and κ are
related by `κ = 2/σ²`, or equivalently `σ = sqrt(2/κ)`.

### Why fixed σ fails at high D

On the unit hypersphere S^(D−1), the expected cosine similarity between two
random unit vectors is 0, with variance 1/D. At D=512, variance = 1/512 ≈ 0.002
— all random pairs have cosine ≈ 0 ± 0.04. This is the concentration of measure
phenomenon: distances concentrate near their mean as D grows.

For SOKM, this means:
- All kernels produce nearly identical scores for any input
- The novelty gate cannot discriminate — everything looks equally novel or familiar
- Fixed `sigma_0` cannot compensate: any single value is either too wide (all
  inputs activate all kernels, no growth) or too narrow (all inputs are novel,
  unbounded growth)

The vMF framing makes the fix precise: at high D, κ must be large to produce a
concentrated distribution. The required κ scales with D. Adaptive σ (B31) allows
kernels to find the right κ for their local cluster rather than sharing a global
value.

### Intrinsic dimensionality and projection

L2-normalised CLIP embeddings are not uniformly distributed on S^511. They occupy
a lower-dimensional submanifold — the intrinsic dimension of the data. Projecting
to a flat subspace of that dimension (PCA + re-normalise) restores tractable
geometry without discarding the spherical structure.

**Projection protocol for normalised embeddings:**
1. Fit PCA on the full dataset (both modalities jointly)
2. Project to target D (estimate intrinsic dim first; 32 is a practical default)
3. Re-normalise (L2) after projection — stay on the sphere
4. Re-derive `sigma_0` from vMF fit on the projected embeddings

Re-normalisation after step 3 is essential: PCA projects onto a flat subspace,
moving points off the sphere. Re-normalising maps them back. Skipping this step
makes the vMF connection invalid and the σ calibration wrong.

**Empirical data (SNLI, CLIP ViT-B/32, 1000 pairs):**

D=512 (raw embeddings):

```
Same-pair cosine:  mean=0.698  std=0.161
Cross-pair cosine: mean=0.561  std=0.129

sigma   intra   inter   ratio
0.5     0.170   0.048    3.6    ← best usable separation at D=512
1.0     0.574   0.429    1.3
```

D=32 (PCA-projected, re-normalised, joint fit):

```
vMF κ̂ per class: entailment=3.65 (r̄=0.113), contradiction=3.47 (r̄=0.107)
→ sigma_0 hint = sqrt(2/3.56) ≈ 0.74

sigma   intra   inter   ratio
0.50    0.079   0.002    41     ← best separation (beats κ hint)
0.74    0.202   0.031     6.5   (κ hint value — suboptimal)
```

At D=512 with fixed σ, the network grew 129 kernels for 2 classes. With adaptive σ
(B31), kernel count dropped to 15. At D=32 with adaptive σ, kernel count is 14 —
comparable to D=512. See `docs/experiments/snli-cross-modal/README.md` and
`docs/experiments/snli-cross-modal/calibration.md` for full results and methodology.

### Caveats

1. **vMF proportionality, not equality.** The constant `exp(−2/σ²)` is absorbed
   into the novelty gate threshold `theta_k`. When deriving `sigma_0` from κ,
   `theta_k` must be re-calibrated accordingly — the two parameters are coupled
   through this constant.

2. **Single-κ assumption.** Fitting one vMF per class assumes each class is
   unimodal on the sphere. Multi-modal classes (multiple sub-clusters) require
   a mixture of vMFs. SOKM handles this naturally — it grows multiple kernels
   per class — but the single-κ calibration will underestimate the required
   kernel count.

3. **Adaptive σ reduces over-segmentation but does not guarantee improved retrieval.**
   B31 (`sigma_lr`) allows kernels to self-calibrate κ from activations. On SNLI,
   adaptive σ reduced kernel count 8–22× at both D=512 and D=32. However, MRR did
   not improve with PCA (D=512 adaptive σ: MRR=0.623, D=32 adaptive σ: MRR=0.569).
   The ceiling is the class overlap in the encoder space, not dimensionality.
   Dimensionality reduction is still the correct prerequisite for D > 64 to restore
   tractable geometry — but it cannot recover separability that the encoder did not
   preserve.

4. **Intrinsic dimension estimation is approximate.** TwoNN and Fisher
   separability give estimates, not exact values. Use them to choose a
   projection target, not as a guarantee.

### References

- Mardia & Jupp (2000) — *Directional Statistics*, Wiley — vMF distribution §9
- Banerjee et al. (2005) — "Clustering on the Unit Hypersphere using von
  Mises-Fisher Distributions" — JMLR 6
- Facco et al. (2017) — "Estimating the intrinsic dimension of datasets by a
  minimal neighborhood information" — Scientific Reports — TwoNN estimator
- Albergante et al. (2019) — "Estimating the effective dimension of large
  biological datasets using Fisher separability analysis" — IJCNN
- Radford et al. (2021) — "Learning Transferable Visual Models From Natural
  Language Supervision" (CLIP) — arXiv 2103.00020
