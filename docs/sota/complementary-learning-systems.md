# Complementary Learning Systems — McClelland et al. 1995

## Source

**Paper:** "Why There Are Complementary Learning Systems in the Hippocampus and Neocortex: Insights from the Successes and Failures of Connectionist Models of Learning and Memory"  
**Authors:** James L. McClelland, Bruce L. McNaughton, Randall C. O'Reilly  
**Year:** 1995  
**Journal:** Psychological Review, 102(3), 419–457  
**DOI:** https://doi.org/10.1037/0033-295X.102.3.419

**Follow-up:** Kumaran, Hassabis & McClelland 2016 — "What Learning Systems do Intelligent Agents Need?"  
**DOI:** https://doi.org/10.1016/j.tics.2016.05.004

---

## The theory

The brain uses two complementary memory systems that solve different problems:

**Hippocampus — fast episodic memory**
- Rapid, one-shot binding of arbitrary co-occurring features
- Pattern-separated storage (orthogonal representations prevent interference)
- Temporary — consolidates to neocortex during sleep/rest
- Retrieval by partial cue (pattern completion)

**Neocortex — slow semantic memory**
- Slow, incremental extraction of statistical regularities
- Overlapping distributed representations
- Permanent — accumulates structure over many exposures
- Retrieval by generalisation

The core insight: a single learning system cannot do both. Fast learning in a distributed system causes catastrophic interference — new patterns overwrite old ones. Slow learning in a pattern-separated system never generalises. You need both, operating at different timescales.

---

## Direct mapping to sokm

| CLS concept | sokm implementation |
|---|---|
| Hippocampus (fast episodic) | `Stm` — short-term memory buffer, capacity-limited, recency-weighted |
| STM blending | `stm_output()` — `λ·c_k + (1-λ)·x` blends current input with recent context |
| Neocortex (slow semantic) | `KernelGraph` — kernels accumulate statistical structure via Hebbian strengthening |
| Pattern separation | Growth rule — new kernel only when no existing kernel explains input (`score < theta_k`) |
| Pattern completion | Propagation — activated kernels spread to associated kernels via Hebbian edges |
| Consolidation | Not implemented — kernels are permanent once grown (extinction is the inverse) |
| Catastrophic interference prevention | Kernel isolation — each kernel is a localised Gaussian, new inputs grow new kernels rather than overwriting existing ones |

---

## Why STM blending exists

The `stm_output()` function (`λ·c_k + (1-λ)·x`) is a direct implementation of hippocampal-neocortical interaction. The STM holds recent activations; the blend output is the hippocampus "replaying" recent experience to the neocortex. In sokm's agent context (`sokm-rs`), the STM blend is the context vector passed to the agent — it carries episodic recency into the semantic retrieval.

The parameter `λ` controls the balance: `λ=1` is pure kernel recall (neocortical), `λ=0` is pure current input (no memory). The default `λ=0.7` reflects the CLS prediction that semantic memory dominates in familiar contexts.

---

## Why Hebbian cross-modal binding exists

CLS predicts that the hippocampus binds arbitrary co-occurring features across modalities in a single episode. sokm's cross-edge strengthen rule (`delta` on co-activation) is the rate-coded implementation of this: repeated co-activation of modal1 kernel i and modal2 kernel j strengthens their cross-edge, encoding the statistical regularity of their co-occurrence.

The cross-edge decay (`xi`) implements the CLS prediction that episodic bindings weaken without reinforcement — the hippocampus does not maintain arbitrary bindings indefinitely.

---

## What CLS predicts that sokm does not yet implement

**Consolidation / replay**: CLS predicts that the hippocampus replays recent episodes to the neocortex during rest, gradually transferring episodic bindings into semantic structure. sokm has no replay mechanism. The STM blend is a weak approximation. A proper consolidation pass would: iterate recent STM entries, strengthen Hebbian edges for co-activated kernels, then decay the STM. This is a natural extension for `sokm-rs`.

**Complementary timescales**: CLS requires the two systems to operate at genuinely different learning rates. In sokm, `lambda_e` (emotion learning rate) and the Hebbian `delta` are both fixed. CLS suggests these should be dynamically coupled — the hippocampal system should slow down when the neocortical system is consolidating.

**Sleep-dependent consolidation**: Not relevant for real-time agents, but worth noting as a theoretical gap.

---

## Implications for the roadmap

- **Step 4 (async binding)**: The temporal window W is the hippocampal binding window — the time within which co-occurring events are treated as a single episode. CLS literature gives empirical estimates: ~100–500ms for human episodic binding. For an agent, W should be set to the agent's "attention span" — the timescale over which co-occurring perceptions are considered causally related.

- **Step 5 (sokm-agent-network)**: The agent network is the neocortex. The modality network is the hippocampus. CLS predicts the agent should receive blended STM output (episodic context) not raw kernel scores (semantic retrieval). This is the correct architecture for the agent context compiler described in earlier sessions.

---

## Recommended reading

1. McClelland, McNaughton & O'Reilly 1995 — the original CLS paper
2. O'Reilly & Rudy 2001 — "Conjunctive representations in learning and memory" — pattern separation mechanics
3. Kumaran, Hassabis & McClelland 2016 — modern update, connects CLS to deep learning
4. Whittington & Bogacz 2019 — connects CLS to predictive coding and Hebbian learning
