# The Binding Problem — von der Malsburg and Neural Synchrony

## Sources

**Original binding proposal:** von der Malsburg 1981 — "The Correlation Theory of Brain Function"  
Internal report, Max-Planck-Institute for Biophysical Chemistry  
Reprinted in: Models of Neural Networks II, Springer 1994

**Synchrony and binding:** Gray & Singer 1989 — "Stimulus-specific neuronal oscillations in orientation columns of cat visual cortex"  
DOI: https://doi.org/10.1073/pnas.86.5.1698

**Review:** Treisman 1996 — "The Binding Problem"  
DOI: https://doi.org/10.1016/S0959-4388(96)80070-5

**Computational model:** Niebur, Koch & Rosin 1993 — "An oscillation-based model for the neuronal basis of attention"  
DOI: https://doi.org/10.1016/0042-6989(93)90043-O

**Rate-coded approximation:** Fries 2005 — "A mechanism for cognitive dynamics: neuronal communication through neuronal coherence"  
DOI: https://doi.org/10.1016/j.tics.2005.08.011

---

## The binding problem

When you perceive a red square and a blue circle, your visual system must bind "red" with "square" and "blue" with "circle" — not "red" with "circle". This is the binding problem: how does the brain associate features that belong to the same object while keeping them separate from features of other objects?

Von der Malsburg's proposal: neurons representing features of the same object fire **synchronously** (in phase), while neurons representing different objects fire **asynchronously** (out of phase). Binding is encoded in the temporal correlation of firing, not in the firing rate.

---

## The rate-coded approximation

Synchrony-based binding requires precise spike timing. Rate-coded networks (including sokm) cannot represent spike timing directly. The rate-coded approximation is:

**Co-activation within a temporal window W ≈ synchrony**

If neuron A and neuron B both fire within window W, they are treated as synchronous. The Hebbian rule then strengthens their connection. This is exactly sokm's cross-modal strengthen rule: if modal1 kernel i and modal2 kernel j both activate within the same tick (W=1 tick), their cross-edge is strengthened.

Fries (2005) formalises this: "communication through coherence" — neurons that are coherent (synchronous) communicate effectively; incoherent neurons do not. In rate-coded terms: co-activation within W is coherence; the cross-edge weight is the coherence strength.

---

## Mapping to sokm

| Synchrony concept | sokm implementation |
|---|---|
| Synchronous firing | Co-activation within same tick |
| Temporal window W | Currently W=1 tick (synchronous only) |
| Hebbian strengthening on synchrony | `cross_strengthen_deltas` + `apply_increments` |
| Coherence strength | Cross-edge weight |
| Desynchronisation / forgetting | Cross-edge decay (`xi`) |
| Binding by synchrony | Cross-edge recall (`recall_from`, `recall_path`) |
| Feature segregation | `require_class_match` — only same-class kernels bind |

---

## The async binding extension (Step 4) in synchrony terms

sokm's current tick-synchronous binding (W=1) is the strictest possible temporal window. The planned async binding extension (Step 4 in roadmap) generalises this to W > 1 ticks.

In synchrony terms: W is the **coherence window** — the time within which two activations are treated as belonging to the same perceptual event. The neuroscience literature gives empirical estimates:

- **Gamma oscillations** (~40Hz): coherence window ~25ms — very tight binding, used for feature integration within a single object
- **Beta oscillations** (~20Hz): coherence window ~50ms — medium binding, used for cross-area communication
- **Theta oscillations** (~8Hz): coherence window ~125ms — loose binding, used for episodic sequence encoding

For an agent operating at 10Hz (100ms per tick), W=1 tick corresponds to gamma-band binding. W=5 ticks corresponds to theta-band binding. The choice of W should reflect the agent's intended binding semantics.

**Asymmetric vs symmetric windows**: von der Malsburg's original proposal is symmetric — A and B bind if they co-occur within ±W/2. Causal binding (A must precede B within W) is a different semantics, relevant for sequence learning. The roadmap's Step 5 (sokm-agent-network) should decide which semantics to implement.

---

## Tensor product representations and binding

Smolensky (1990) proposed an alternative to synchrony: bind features by taking their **tensor product**. The binding of "red" and "square" is the tensor `red ⊗ square`, a vector in a higher-dimensional space. Retrieval unbinds by projecting back.

For sokm, this is relevant as an analysis tool rather than an implementation strategy:

- A sokm cross-edge weight `w(i,j)` approximates the `(i,j)` entry of the tensor product matrix between modal1 and modal2 kernel activations
- The full cross-edge store `CrossEdgeStore` is a sparse approximation of the full tensor product matrix
- `recall_from()` computes `W · score_modal1` — a matrix-vector product, which is the tensor product retrieval operation

This means sokm's cross-modal recall is a **sparse tensor product retrieval**. The Smolensky framework gives a theoretical upper bound on retrieval quality: the sparse approximation error is bounded by the weight of dropped edges (edges below `min_weight`).

**Compressed knowledge via tensor decomposition**: if the full cross-edge matrix `W` (modal1_kernels × modal2_kernels) is low-rank, it can be compressed via SVD or Tucker decomposition. This would replace the `CrossEdgeStore` HashMap with two smaller matrices. Relevant when kernel counts are large (>1000 per modality). Not currently planned but worth noting as a future optimisation path.

---

## Implications for the roadmap

**Step 4 (async binding)**: the temporal window W is the coherence window. Set W based on the agent's tick rate and the desired binding semantics. Start with W=3–5 ticks (loose binding) and measure R@K (see `sota-cross-modal-evaluation.md`). Tighten W if false bindings appear; loosen W if true bindings are missed.

**Step 5 (sokm-agent-network)**: the event-driven architecture maps directly to the synchrony model. `ActivationEvent` is a spike. The network observer detects co-activation within W — this is coherence detection. The temporal window W per edge (mentioned in the roadmap) corresponds to per-connection coherence windows, which is the biologically accurate model.
