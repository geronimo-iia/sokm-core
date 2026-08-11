# SOTA Reference Index

Documents in this directory position sokm-core against the relevant academic literature.
Each document covers one research area: sources, structural comparison with sokm, and actionable implications for the roadmap.

---

## Documents

| File | Topic | Roadmap relevance |
|---|---|---|
| `modern-hopfield-networks.md` | Retrieval mathematics, capacity bounds, attention equivalence | Step 4 (async binding W parameter) |
| `complementary-learning-systems.md` | Neuroscience basis for STM/LTM split and Hebbian cross-modal | Justifies current architecture; Step 4, Step 5 |
| `continual-learning.md` | EWC, Progressive Networks, PackNet — catastrophic forgetting prevention | Importance-weighted extinction improvement; Step 6 multi-layer LTM |
| `online-kernel-methods.md` | Convergence bounds, budget maintenance, theta_k as approximation parameter | `theta_k` tuning; kernel merge improvement |
| `cross-modal-evaluation.md` | R@K, MedR, MRR metrics from CLIP/ALIGN; benchmark construction for sokm | Missing benchmark — add to test-coverage-gaps.md |
| `binding-problem.md` | Von der Malsburg synchrony, rate-coded approximation, temporal window W | Step 4 (W semantics); Step 5 (causal vs symmetric binding) |
| `intrinsic-motivation.md` | Schmidhuber curiosity, Oudeyer learning progress, count-based exploration | Step 5 agent attention ranking; salience score usage |
| `adaptive-resonance-theory.md` | ART vigilance, stability theorem, FusionART multi-modal | Step 5 (resonance check design); vigilance vs theta_k |
| `tensor-product-representations.md` | Cross-edge store as sparse tensor product; SVD compression; HRR | Post-training analysis; cross-edge compression for large kernel counts |

---

## Key gaps identified

These are actionable items surfaced by the literature review, not yet in the improvement docs:

1. **Importance-weighted extinction** (`continual-learning.md`, `online-kernel-methods.md`): extinction score should weight by incident edge strength, not just recency. Hub kernels should survive longer.

2. **Cross-modal retrieval benchmark** (`cross-modal-evaluation.md`): R@K evaluation is missing from the test suite. Add as gap #7 in `docs/improvements/test-coverage-gaps.md`.

3. **Rank analysis diagnostic** (`tensor-product-representations.md`): post-training SVD rank of `CrossEdgeStore` reveals how many independent cross-modal concepts were learned. Implement in `sokm-rs`.

4. **ART stability analysis** (`adaptive-resonance-theory.md`): sokm has no stability theorem. Before Step 5, determine whether the Hebbian update rule satisfies a weaker stability condition.

5. **theta_k as approximation parameter** (`online-kernel-methods.md`): the `O(1/ε²)` bound from sparse online kernel methods gives a principled way to set `theta_k` based on desired approximation quality. Document in `docs/algorithm.md`.
