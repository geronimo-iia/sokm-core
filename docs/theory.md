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
   harness to replace with measurements.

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

4. **`theta_k` and `p1_kernel` interact.** Lower `theta_k` → more insertions →
   higher B for the same `p1_kernel`. To target a specific B, both parameters
   must be tuned jointly.

### References

- Csató & Opper 2002 — "Sparse On-Line Gaussian Processes" — Neural Computation 14(3)
- Engel, Mannor & Meir 2004 — "The Kernel Recursive Least Squares Algorithm" — IEEE TSP 52(8)
- Kivinen, Smola & Williamson 2004 — "Online Learning with Kernels" — IEEE TSP 52(8) — DOI: https://doi.org/10.1109/TSP.2004.830991
- Dekel, Shalev-Shwartz & Singer 2008 — "The Forgetron" (analogy only) — arXiv cs/0512039
