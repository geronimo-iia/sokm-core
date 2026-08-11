# Adaptive Resonance Theory — Grossberg, Carpenter & ART variants

## Sources

**ART original:** Grossberg 1976 — "Adaptive pattern classification and universal recoding"  
Biological Cybernetics 23, 121–134  
DOI: https://doi.org/10.1007/BF00344744

**ART 2:** Carpenter & Grossberg 1987 — "ART 2: Self-organization of stable category recognition codes for analog input patterns"  
Applied Optics 26(23), 4919–4930

**Fuzzy ART:** Carpenter, Grossberg & Rosen 1991 — "Fuzzy ART: Fast stable learning and categorization of analog patterns by an adaptive resonance system"  
Neural Networks 4(6), 759–771

**ARTMAP:** Carpenter et al. 1991 — "ARTMAP: Supervised real-time learning and classification of nonstationary data by a self-organizing neural network"  
Neural Networks 4(5), 565–588

**FusionART:** Tan et al. 2007 — "FusionART: A Fusion Architecture for Learning, Cognitive Mapping, and Navigation"  
DOI: https://doi.org/10.1109/TNN.2007.894049

**Review:** Grossberg 2013 — "Adaptive Resonance Theory: How a brain learns to consciously attend, learn, and recognize a changing world"  
Neural Networks 37, 1–47  
DOI: https://doi.org/10.1016/j.neunet.2012.09.017

---

## What ART is

Adaptive Resonance Theory is a family of neural network architectures for online, unsupervised (and supervised) category learning. The core mechanism:

1. **Bottom-up activation**: input activates the best-matching category node (winner-takes-all)
2. **Top-down expectation**: the winning node generates a top-down template of what it expects to see
3. **Resonance check (vigilance)**: if the match between input and template exceeds vigilance threshold `ρ`, resonance occurs — the category is confirmed and its weights are updated
4. **Mismatch reset**: if match < `ρ`, the winning node is inhibited and the next-best node is tried. If no node resonates, a new category node is created.

The vigilance parameter `ρ ∈ [0,1]` controls category granularity: high `ρ` → many fine-grained categories; low `ρ` → few coarse categories.

---

## ART vs sokm: structural comparison

| Property | ART (Fuzzy ART) | sokm |
|---|---|---|
| Category creation | Mismatch reset → new node | `score < theta_k` → new kernel |
| Category matching | Fuzzy AND / min operation | Gaussian activation |
| Vigilance / threshold | `ρ` — match ratio | `theta_k` — activation threshold |
| Top-down expectation | Yes — template matching | No — purely bottom-up |
| Weight update rule | Slow learning (Hebbian-like) | Hebbian strengthen/decay |
| Stability guarantee | Proven (ART stability theorem) | Not proven |
| Online, incremental | Yes | Yes |
| Catastrophic forgetting | Prevented by design | Prevented by design |
| Cross-modal | FusionART only | Native (cross-edge store) |
| Temporal structure | No (ART 1/2/Fuzzy) | Yes (STM, tick-based) |
| Emotion | No | Yes |

---

## The vigilance parameter is sokm's `theta_k`

ART's vigilance `ρ` and sokm's `theta_k` solve the same problem: when is an input "explained" by an existing category, and when does it require a new one?

In Fuzzy ART, the match function is `M(x, w) = |x ∧ w| / |x|` where `∧` is fuzzy AND (min). Resonance occurs when `M > ρ`.

In sokm, the match function is `K_i(x) = exp(-‖x-c_i‖²/σ²)`. Growth occurs when `max_i K_i(x) < theta_k`.

The key difference: ART's match function is a ratio (scale-invariant), sokm's is an absolute score (scale-dependent). This means sokm's `theta_k` must be tuned relative to the input space scale, while ART's `ρ` is dimensionless.

**Practical implication**: if sokm inputs are not normalised, `theta_k` must be set carefully. ART's vigilance is more robust to unnormalised inputs. This is a known limitation of sokm's growth rule.

---

## ART's stability theorem — what sokm lacks

ART's central theoretical result: **the ART stability theorem** (Carpenter & Grossberg 1987). It proves that:
1. ART will never modify a previously learned category in a way that causes it to misclassify previously learned inputs
2. The number of categories is bounded by the number of distinct input patterns
3. Learning converges in finite time for any finite input set

sokm has no equivalent theorem. The Hebbian strengthen/decay rule can in principle modify kernel weights in ways that degrade previously learned associations. The extinction rule can remove kernels that were needed for correct recall.

This is the most significant theoretical gap between ART and sokm. Before Step 5 (sokm-agent-network), it is worth understanding whether sokm's Hebbian update rule satisfies a weaker stability condition — for example, whether the total associative capacity (sum of edge weights) is bounded.

---

## ART's mismatch reset vs sokm's growth rule

ART's mismatch reset is more sophisticated than sokm's growth rule:

1. ART tries the best match first, then the second-best, etc. — it searches for any resonating node before creating a new one
2. sokm creates a new kernel immediately when `max_score < theta_k` — it does not try partial matches

This means sokm may create more kernels than ART for the same input stream, because sokm does not attempt to find a "good enough" existing kernel — it only checks the maximum score. ART's search is more conservative.

**Implication**: sokm's kernel count grows faster than ART's category count for the same `theta_k` / `ρ` equivalence. If kernel count is a concern, consider implementing a "second-chance" check: before growing, check if any kernel within `2*theta_k` exists and could be updated instead. This is a partial implementation of ART's search.

---

## FusionART and sokm's ModalNetwork

FusionART (Tan et al. 2007) extends ART to multiple input channels (modalities). Each modality has its own ART module; a fusion module combines their activations. The vigilance check is applied to the combined activation.

This is structurally similar to sokm's `GestaltKernelGraph` (two modalities, combined tick) and `ModalNetwork` (N modalities, separate ticks + cross-edge store).

Key difference: FusionART's fusion is synchronous and hard-coupled (all modalities must resonate simultaneously). sokm's cross-modal binding is asynchronous and soft-coupled (cross-edges strengthen on co-activation, but modalities tick independently). sokm's approach is more flexible for agents where modalities have different sampling rates.

---

## What to read before Step 5

Before implementing `sokm-agent-network` (Step 5), read:

1. **Fuzzy ART** (Carpenter et al. 1991) — the cleanest ART variant, directly comparable to sokm's growth rule
2. **ARTMAP** (Carpenter et al. 1991) — supervised ART, relevant for the class-label inheritance mechanism in sokm
3. **FusionART** (Tan et al. 2007) — multi-modal ART, directly comparable to `ModalNetwork`
4. **Grossberg 2013 review** — comprehensive overview, connects ART to consciousness and attention

The specific question to answer before Step 5: does sokm's event-driven, asynchronous modality architecture require a different resonance check than FusionART's synchronous check? If modalities tick at different rates, the "same event" concept becomes ambiguous — this is the core design question for Step 5.
