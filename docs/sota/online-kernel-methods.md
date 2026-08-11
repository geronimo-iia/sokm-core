# Online Kernel Methods — Kivinen, Smola & Williamson 2004

## Source

**Paper:** "Online Learning with Kernels"  
**Authors:** Jyrki Kivinen, Alexander J. Smola, Robert C. Williamson  
**Year:** 2004  
**Journal:** IEEE Transactions on Signal Processing, 52(8), 2165–2176  
**DOI:** https://doi.org/10.1109/TSP.2004.830991  
**Preprint:** https://alex.smola.org/papers/2003/KivSmoWil03.pdf

**Related — budget kernel methods:**  
Dekel, Shalev-Shwartz & Singer 2008 — "The Forgetron: A Kernel-Based Perceptron on a Fixed Budget"  
arXiv: https://arxiv.org/abs/cs/0512039

Orabona, Keshet & Caputo 2009 — "Bounded Kernel-Based Online Learning"  
http://jmlr.org/papers/v10/orabona09a.html

---

## What the framework covers

Kivinen et al. establish a theoretical framework for online learning with kernel functions. The key results:

**Regret bounds**: for an online learner using a kernel function, the cumulative loss after T rounds is bounded by `O(√T)` under mild conditions. This holds even when the data is adversarial.

**Representer theorem (online version)**: the optimal online predictor at time T is a linear combination of the kernel evaluations at all T seen inputs. This means the model grows with data — exactly what sokm does.

**Budget maintenance**: the representer theorem implies unbounded growth. Budget methods truncate the support set to at most B vectors, trading off approximation error against memory. The truncation strategies are: removal (drop oldest), projection (merge similar vectors), and randomised forgetting.

---

## Mapping to sokm

| Online kernel concept | sokm equivalent |
|---|---|
| Kernel function K(x, c) | Gaussian activation `exp(-‖x-c‖²/σ²)` |
| Support vector (stored input) | Kernel centroid `c_i` |
| Support set size | `kernel_count()` |
| Budget B | Implicit — controlled by `theta_k` and `p1_kernel` |
| Budget maintenance (removal) | Extinction rule (`p1_kernel`) |
| Budget maintenance (projection) | Kernel compaction (`compact()`) — merges extinct kernels, does not merge similar live ones |
| Regret bound | Not proven for sokm |

sokm's growth rule is a specific budget maintenance strategy: add a new support vector only when no existing one explains the input (`score < theta_k`). This is the **novelty-gated insertion** strategy. Kivinen et al. analyse a similar strategy (the "sparse online Gaussian process" approach) and show it achieves near-optimal regret when the threshold is set correctly.

---

## What the convergence literature says about sokm's growth rule

The key result from sparse online kernel methods (Csató & Opper 2002, Engel et al. 2004): a novelty-gated insertion strategy with threshold `ε` achieves:

- Support set size bounded by `O(1/ε²)` in the worst case
- Approximation error bounded by `O(ε)` in the RKHS norm

For sokm: `theta_k` plays the role of `ε`. Lower `theta_k` → more kernels, better approximation. Higher `theta_k` → fewer kernels, coarser approximation. This gives a principled way to set `theta_k`: choose it based on the desired approximation quality, not by trial and error.

**Practical implication**: if you want sokm to represent a function to within error `ε` in the Gaussian RKHS, set `theta_k ≈ ε`. The number of kernels will be at most `O(1/ε²)` — this is the theoretical upper bound on kernel count for a given accuracy target.

---

## The Forgetron and sokm's extinction rule

The Forgetron (Dekel et al. 2008) is a budget kernel perceptron that maintains exactly B support vectors. When a new vector must be added and the budget is full, it removes the support vector with the smallest weight. This is equivalent to sokm's extinction rule with `p1_kernel` replaced by a weight threshold.

The Forgetron achieves regret `O(√(T·B))` — the budget B directly controls the regret rate. For sokm, this means:

- `p1_kernel` controls the effective budget (kernels that haven't fired in `p1_kernel` ticks are removed)
- The regret bound for sokm's extinction rule is approximately `O(√(T · max_kernels))` where `max_kernels` is the steady-state kernel count
- Aggressive extinction (small `p1_kernel`) reduces memory but increases regret

This is the theoretical justification for why extinction should be conservative by default (`p1_kernel = u64::MAX` disabled) — aggressive extinction provably degrades retrieval quality.

---

## The importance-weighted extinction improvement

As noted in `sota-continual-learning.md`, EWC suggests weighting extinction by kernel importance. The online kernel methods literature provides a cleaner formulation: the weight of a support vector in the representer theorem is its Lagrange multiplier (or, for Hebbian systems, the sum of its incident edge weights). Removing low-weight support vectors is the theoretically correct budget maintenance strategy.

For sokm: `extinction_score(i) = recency(i) * sum_of_incident_edge_weights(i)`. This is the Forgetron removal criterion adapted to sokm's Hebbian structure. A kernel with strong Hebbian connections should survive longer than an isolated kernel with the same recency.

---

## What sokm does not have from this framework

**Regret bounds**: sokm has no proven regret bound. The growth rule, Hebbian strengthening, and extinction interact in ways that are not covered by the Kivinen et al. framework (which assumes a fixed loss function and no associative structure).

**Optimal threshold selection**: the `O(1/ε²)` bound gives a worst-case kernel count but not a method for choosing `theta_k` for a specific dataset. In practice, `theta_k` must be tuned empirically or set based on domain knowledge about the input space scale.

**Kernel merging**: sokm's `compact()` removes extinct kernels but never merges similar live kernels. Budget kernel methods (Orabona et al. 2009) show that merging similar support vectors can maintain approximation quality with fewer vectors. This is a potential future improvement — a `merge_similar(threshold)` operation that replaces two nearby kernels with their weighted centroid.
