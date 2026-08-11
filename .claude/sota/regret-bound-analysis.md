# Approximation Error Bound — sokm Growth Rule (AF-3)

## Correct theoretical framework

sokm is unsupervised. The Forgetron bound O(√(T·B)) counts classification mistakes
over T supervised rounds — inapplicable here. There is no correct label to be wrong
about on each tick.

The correct framework is **RKHS approximation error** from the sparse online Gaussian
process literature:

> Csató & Opper 2002, Engel et al. 2004: a novelty-gated insertion strategy with
> threshold ε achieves approximation error O(ε) in the RKHS norm, with support set
> size bounded by O(1/ε²).

In sokm terms:
- `theta_k` plays the role of ε
- The kernel set approximates the full kernel machine to within O(`theta_k`) RKHS error
- Support set size is bounded by O(1/`theta_k`²)

This is the principled grounding for `theta_k` and `p1_kernel` defaults.

## Framework mapping

The Forgetron analogy is kept below as **intuition only** for the extinction mechanism.
It is not a proof of any sokm bound.

| Forgetron concept (analogy) | sokm equivalent |
|---|---|
| Budget B | Steady-state kernel count, controlled by `p1_kernel` |
| Support vector removal | Extinction: kernels inactive for `p1_kernel` ticks are dropped |
| Per-step insertion criterion | Novelty gate: `score < theta_k` → insert |

**Budget definition for sokm:** B is not a hard cap. It is the steady-state
kernel count reached when insertion rate (novelty) equals extinction rate
(inactivity). `p1_kernel` sets the extinction window; shorter window → lower B.

## RKHS approximation bound

```
Approximation error = O(theta_k)    [RKHS norm]
Support set size    = O(1/theta_k²) [worst case]
```

Lower `theta_k` → smaller error, more kernels. Higher `theta_k` → coarser
approximation, fewer kernels. This gives a principled method for setting `theta_k`:
choose based on desired approximation quality, not by trial and error.

`p1_kernel` interacts by removing kernels that would otherwise persist. Aggressive
extinction (small `p1_kernel`) can reduce B below the O(1/`theta_k`²) ceiling —
trading memory for potential re-insertion cost when removed patterns recur.

## p1_kernel → estimated B → approximation quality

`p1_kernel` sets the extinction window in ticks. Shorter window = more aggressive
extinction = lower B = less memory, potentially more re-insertions.

Assumptions:
- Input stream has moderate novelty: ~10–20% of ticks trigger kernel insertion
- `theta_k` is fixed

**Note: "Estimated B" values below are plausible estimates, not measurements.**
EV-2 (bench harness, improvement-backlog.md) must validate these before the table
can be used for tuning guidance.

| `p1_kernel` (ticks) | Estimated B (steady-state kernels) | B relative to O(1/theta_k²) ceiling |
|---|---|---|
| 100 | ~20–50 | well below ceiling — aggressive pruning |
| 1 000 | ~50–200 | moderate pruning |
| 10 000 | ~200–800 | near ceiling for typical theta_k values |
| `u64::MAX` (disabled) | converges if input space finite; unbounded otherwise | at ceiling or above |

## Recommended p1_kernel range

**Conservative default (memory-first):** `p1_kernel = 10 000`
- B approaches the O(1/`theta_k`²) ceiling
- Full approximation quality is maintained
- Risk: high memory use on long streams with diverse inputs

**Aggressive default (memory-first):** `p1_kernel = 500`
- B stays well below ceiling
- Lower memory footprint
- Risk: frequent re-insertion if stream has recurring patterns with long gaps

**Practical guidance:**
- For short streams (T < 10 000): `p1_kernel` barely matters; use 10 000 (conservative).
- For long streams (T > 100 000): keep `p1_kernel` ≤ 1 000 to prevent B from growing
  proportionally with stream length.
- Disable extinction only when the input distribution is known to be finite and bounded
  — in that case B converges naturally and extinction is unnecessary. On open-ended
  input streams, disabling extinction causes unbounded growth.

## Caveats

1. **Estimates unvalidated.** The "estimated B" column requires EV-2 (bench harness)
   to replace with measurements. Do not use these numbers for production tuning until
   EV-2 is complete.

2. **Forgetron is analogy, not proof.** The intuition that shorter `p1_kernel` →
   lower B → worse approximation is sound. But the Forgetron's O(√(T·B)) bound is a
   supervised classification result and cannot be cited for sokm.

3. **Open question: retrieval quality bound under Hebbian dynamics.** Csató & Opper
   and Engel et al. assume a kernel machine with fixed weights after insertion. sokm's
   Hebbian edge strengthening changes kernel influence post-insertion — the RKHS bound
   characterises geometric coverage of the kernel set, not associative retrieval quality.
   A formal retrieval quality bound for sokm would require extending the sparse GP
   approximation theory to account for post-insertion weight dynamics. This is the
   missing piece if sokm ever needs a provable end-to-end quality guarantee.

4. **theta_k and p1_kernel interact.** Lower `theta_k` → more insertions → higher B
   for the same `p1_kernel`. To target a specific B, both parameters must be tuned
   jointly.

## References

- Csató & Opper 2002 — "Sparse On-Line Gaussian Processes" — Neural Computation 14(3)
- Engel, Mannor & Meir 2004 — "The Kernel Recursive Least Squares Algorithm" — IEEE TSP 52(8)
- Dekel, Shalev-Shwartz & Singer 2008 — "The Forgetron" (analogy only) — arXiv cs/0512039
- `docs/sota/online-kernel-methods.md` §"What the convergence literature says about sokm's growth rule"
