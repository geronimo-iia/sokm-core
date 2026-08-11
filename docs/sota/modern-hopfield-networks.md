# Modern Hopfield Networks — Ramsauer et al. 2020

## Source

**Paper:** "Hopfield Networks is All You Need"  
**Authors:** Hubert Ramsauer, Bernhard Schäfl, Johannes Lehner, Philipp Seidl, Michael Widrich, Thomas Adler, Lukas Gruber, Markus Holzlehner, Milena Pavlovic, Geir Kjetil Nilsen, Igor Sandve, Victor Greiff, David Kreil, Michael Kopp, Günter Klambauer, Johannes Brandstetter, Sepp Hochreiter  
**Year:** 2020  
**arXiv:** https://arxiv.org/abs/2008.02217  
**ICLR 2021:** https://openreview.net/forum?id=gOmrAbmgADz  
**Code:** https://github.com/ml-jku/hopfield-layers

---

## What it is

Classical Hopfield Networks (Hopfield 1982) store binary patterns as fixed points of an energy function. Retrieval is iterative and capacity is limited to ~0.14N patterns for N neurons.

Modern Hopfield Networks replace the binary state and Hebbian storage rule with continuous states and a new energy function:

```
E = -lse(β, Xᵀξ) + ½ξᵀξ + (1/β)log(N) + ½M²
```

where `lse` is the log-sum-exp, `X` is the stored pattern matrix, `ξ` is the query state, `β` is an inverse temperature, and `M` is the maximum norm of stored patterns.

The update rule that minimises this energy is:

```
ξ_new = X · softmax(β · Xᵀ · ξ)
```

This converges in **one step** for well-separated patterns. Storage capacity is **exponential** in the pattern dimension: `exp(α·d/2)` patterns for dimension `d`.

---

## The attention equivalence

The update rule is mathematically identical to the attention mechanism in Transformers:

```
Attention(Q, K, V) = softmax(QKᵀ/√d) · V
```

With `Q = ξ` (query), `K = X` (stored patterns as keys), `V = X` (patterns as values), `β = 1/√d`. This is not an analogy — it is the same operation. Ramsauer et al. prove that a Transformer attention head is a Modern Hopfield Network performing one retrieval step.

---

## Structural comparison with sokm

| Property | Modern Hopfield | sokm |
|---|---|---|
| Pattern storage | Static matrix X | Dynamic kernel set (grow/die) |
| Retrieval | `softmax(β·Xᵀξ)` | Gaussian scoring + Hebbian propagation |
| Capacity | Exponential in d | Unbounded (kernels grow) |
| Temporal structure | None | STM blending, tick-based |
| Online learning | No | Yes |
| Cross-modal | No | Yes (cross edges) |
| Emotion/attention | No | Yes |
| Convergence bounds | Proven | Not proven |

The retrieval operation `softmax(β·Xᵀξ)` is the continuous limit of sokm's Gaussian scoring when all kernels have equal sigma and beta = 1/sigma². The key structural difference: Hopfield retrieves from a fixed set, sokm retrieves from a set that changes over time.

---

## What sokm can learn from this

### 1. Retrieval mathematics

The softmax formulation gives a cleaner theoretical handle on retrieval quality. sokm's Gaussian scoring is equivalent to Hopfield retrieval with per-kernel temperature (sigma). The Hopfield energy function could be used to analyse sokm's retrieval stability — does a given kernel configuration have well-separated fixed points?

### 2. Capacity analysis

Hopfield's exponential capacity bound applies when patterns are random and well-separated. sokm's growth rule (add kernel when no existing kernel explains input) is a constructive version of this: it ensures patterns are separated by at least `theta_k`. The Hopfield capacity result gives a theoretical upper bound on how many kernels sokm can usefully maintain before retrieval degrades.

### 3. Beta / sigma relationship

In Hopfield, `β` controls retrieval sharpness — high `β` gives winner-takes-all, low `β` gives diffuse retrieval. In sokm, `sigma` plays the same role inversely. The Hopfield literature on optimal `β` selection (Krotov & Hopfield 2016, Demircigil et al. 2017) is directly applicable to sokm's `sigma_0` and `theta_k` tuning.

### 4. Async binding extension (Step 4)

The temporal window W in sokm's planned async binding extension has a Hopfield analogue: the inverse temperature `β` controls how sharply the network commits to a single pattern. A low-`β` (high-temperature) Hopfield network is equivalent to a sokm with a wide temporal window — many patterns partially activate simultaneously. This framing may suggest a principled way to set W.

---

## What Hopfield cannot do that sokm does

- **Online growth**: Hopfield requires all patterns to be stored before retrieval. sokm grows kernels incrementally from the data stream.
- **Extinction**: Hopfield has no mechanism to forget stale patterns. sokm's `p1_kernel` extinction rule is a form of memory management Hopfield lacks entirely.
- **Temporal structure**: Hopfield is memoryless between retrievals. sokm's STM blending carries recent context forward.
- **Cross-modal binding**: Hopfield operates on a single pattern space. sokm's cross-edge store is a directed bipartite associative structure with no Hopfield equivalent.
- **Emotion modulation**: No equivalent in Hopfield.

---

## Recommended reading order

1. Ramsauer et al. 2020 (arXiv:2008.02217) — the main paper
2. Krotov & Hopfield 2016 (arXiv:1606.01164) — dense associative memories, precursor
3. Demircigil et al. 2017 (arXiv:1702.01929) — exponential capacity proof
4. Millidge et al. 2022 (arXiv:2206.01820) — connects Hopfield to predictive coding, relevant for the emotion layer
