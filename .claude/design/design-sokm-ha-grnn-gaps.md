# HA-GRNN Gap Analysis: sokm-core vs Full System

## What this document is

A precise mapping of every HA-GRNN component described in Hoya (2005) against what
sokm-core currently implements. For each gap, a concrete design proposal.

This is not a priority list. It is a complete register so nothing is forgotten.

---

## Coverage Map

### Fully implemented — no action needed

| Component | Hoya ref | sokm-core location |
|---|---|---|
| Gaussian activation | Eq 3.8 | `sokm-kernel::activation::gaussian` |
| Compact polynomial activation | Eq 3.10 | `sokm-kernel::activation::compact` |
| Growth rule (direct + propagated) | Eq 3.8 gate + Step 2.1 | `sokm-kernel::growth`, `KernelGraph::tick` |
| Link decay | Eq 4.1 | `sokm::ops::decay` |
| Binary propagation | Eq 4.4 | `sokm::ops::propagate` |
| Soft propagation | Eq 4.3 | `sokm::ops::propagate_soft` |
| Hebbian strengthening (score-weighted) | Eqs 4.6–4.7 | `sokm::ops::strengthen` |
| Weight + inactivity pruning | Rule 2, Rule 3 | `sokm::ops::prune` |
| Kernel extinction | Rule 3 | `KernelGraph::tick`, `KernelStore::mark_extinct` |
| STM bounded buffer + eviction | p.164 | `sokm-kernel::stm::Stm` |
| STM blend output | Eq 10.5 | `Stm::blend_output` |
| Per-kernel emotion variables | Eq 10.8 | `sokm-emotion::update::update_kernel_emotion_var` |
| Global emotion state update | Eq 10.6 | `sokm-emotion::update::update_global_emotion` |
| Attentive condition | Eq 10.7 | `sokm-emotion::update::is_attentive` |
| Label inheritance | §4.3 | `KernelGraph::tick` step 10 |
| Cross-modal Hebbian (2 modalities) | Eqs 4.1,4.3,4.7 inferred | `sokm-multimodal` |

---

## Gaps — what is missing

### Gap 1: HA-GRNN output layer (Eq 10.3)

**What Hoya specifies:**
```
o_NET = max(v_1 · o_LTM1, v_2 · o_LTM2, …)
v_i = 0.8 · (1 − 0.05 · (i − 2))
```
Multiple LTM layers with decreasing weights. Intuition LTM (layer 1) dominates.
Output is the weighted max across layers, not a sum.

**What sokm-core has:**
A single `KernelGraph` / `EmotionalKernelGraph`. No concept of LTM layers, no
`v_i` weight schedule, no weighted-max output combiner.

**Design:**

New crate `sokm-ltm` or a module in a future `sokm-ha` crate.

```rust
/// One LTM layer with its weight in the HA-GRNN output combiner.
pub struct LtmLayer<S, K> {
    pub graph: EmotionalKernelGraph<S, K>,
    /// v_i = 0.8 * (1 - 0.05 * (i - 2)) where i is 1-indexed layer position.
    pub weight: f64,
}

/// Compute v_i for layer at 1-indexed position i. [Hoya Eq 10.3]
pub fn ltm_weight(i: usize) -> f64 {
    0.8 * (1.0 - 0.05 * (i as f64 - 2.0))
}

/// HA-GRNN output combiner. [Hoya Eq 10.3]
/// Returns max(v_i * o_LTMi) across all layers.
pub fn ha_grnn_output(layer_outputs: &[(f64, f64)]) -> f64 {
    // layer_outputs: (v_i, o_LTMi)
    layer_outputs
        .iter()
        .map(|(v, o)| v * o)
        .fold(f64::NEG_INFINITY, f64::max)
}
```

**Open question:** Hoya does not define `o_LTMi` precisely for the kernel memory case.
It is presumably the STM blend output or the best-matching kernel activation.
Needs clarification before implementation.

---

### Gap 2: Multi-layer LTM structure

**What Hoya specifies:**
```
M_LTM,Total = M_LTM,1 + N_cl · (M_LTM,2 + M_LTM,3)
```
Three LTM layers with distinct roles:
- LTM1: intuition — class-agnostic, highest weight
- LTM2: per-class associative memory — one instance per class `N_cl`
- LTM3: per-class detailed memory — one instance per class `N_cl`

**What sokm-core has:**
A single `KernelGraph`. No layer hierarchy, no per-class instantiation.

**Design:**

```rust
/// HA-GRNN memory structure. [Hoya p.246]
pub struct HaGrnnMemory<S, K> {
    /// LTM1 — intuition layer, class-agnostic, weight v_1.
    pub ltm1: EmotionalKernelGraph<S, K>,
    /// LTM2 — per-class associative, one per class. Weight v_2.
    pub ltm2: HashMap<u32, EmotionalKernelGraph<S, K>>,
    /// LTM3 — per-class detailed, one per class. Weight v_3.
    pub ltm3: HashMap<u32, EmotionalKernelGraph<S, K>>,
}
```

Input routing: LTM1 receives all inputs. LTM2/LTM3 receive only inputs of their class.
On tick, the class label determines which LTM2/LTM3 instance is activated.
New class encountered → new LTM2/LTM3 instance created dynamically.

**Note:** `EmotionalKernelGraph` is generic over `S` and `K`. `HaGrnnMemory` would
require all layers to share the same concrete types, or use `Box<dyn ...>` (see
`design-sokm-network.md` for the tradeoffs). For a concrete application crate,
same types is the right constraint.

---

### Gap 3: Phase 3 — self-evolution

**What Hoya specifies:**
External input is blocked. The LTM uses its own stored centroids as the training
stream and reorganises itself — pruning weak associations, strengthening consistent
ones. Hoya calls this "self-evolution." No convergence guarantee is provided.

**What sokm-core has:**
`KernelGraph::tick` always takes an external `x: &[f64]`. There is no mode where
the graph feeds itself. Phase 3 does not exist.

**Design:**

Phase 3 is a **tick loop driven by the graph's own centroids**, not a new primitive.
It does not require changes to `KernelGraph`. It is an orchestration pattern:

```rust
/// Run one Phase 3 self-evolution pass over all live kernels. [Hoya Phase 3]
///
/// Iterates all non-extinct kernels, uses each centroid as input to tick().
/// External input is blocked — the graph trains on its own memory.
/// No convergence guarantee. Caller decides how many passes to run.
///
/// Returns number of kernels used as training inputs (= live kernel count).
pub fn phase3_pass<S, K>(
    graph: &mut EmotionalKernelGraph<S, K>,
    e_target: [f64; 2],
    base_tick: u64,
    decay: DecayMode,
) -> usize
where
    S: EdgeStore<usize> + Reindex,
    K: KernelStore,
{
    let n = graph.kernel_count();
    let mut count = 0;
    // Collect centroids first — cannot borrow graph mutably while iterating kernels.
    let centroids: Vec<Vec<f64>> = (0..n)
        .filter(|&i| !graph.graph.kernels().is_extinct(i))
        .map(|i| graph.graph.kernels().centroid(i).to_vec())
        .collect();

    for (offset, centroid) in centroids.iter().enumerate() {
        graph.tick(centroid, None, e_target, base_tick + offset as u64, decay);
        count += 1;
    }
    count
}
```

**Placement:** free function in a `sokm-ha` crate or in `sokm-emotion` as an
optional utility. Does not belong in `sokm-kernel` — it is an application-level
orchestration pattern, not a primitive.

**Open question:** Hoya does not specify how many Phase 3 passes to run, what
`e_target` to use during self-evolution, or how to detect convergence. These are
empirical decisions. The function above runs one pass; the caller loops.

---

### Gap 4: 5-phase training scheduler

**What Hoya specifies:**

| Phase | External input | What happens |
|---|---|---|
| 1 | On | STM kernels form from input stream |
| 2 | On | LTM kernels consolidate from STM |
| 3 | Off | LTM reconfigures from own centroids |
| 4 | On | LTM Net1 (intuition) crystallises |
| 5 | On | Attentive state: emotion gates kernel selection |

**What sokm-core has:**
No scheduler. `KernelGraph::tick` is a single-phase operation. The caller decides
what to feed and when. Phase transitions are not modelled.

**Design:**

The scheduler is pure orchestration — it decides which graph receives which input
at which phase. It does not require new primitives.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingPhase {
    Phase1, // STM formation
    Phase2, // LTM consolidation
    Phase3, // Self-evolution (external input blocked)
    Phase4, // Intuition crystallisation
    Phase5, // Attentive gating
}

pub struct PhaseScheduler {
    pub current: TrainingPhase,
    /// Tick counts per phase before automatic transition.
    /// None = manual transition only.
    pub phase_ticks: [Option<u64>; 5],
    ticks_in_phase: u64,
}

impl PhaseScheduler {
    pub fn advance(&mut self) -> TrainingPhase {
        self.ticks_in_phase += 1;
        if let Some(limit) = self.phase_ticks[self.current as usize] {
            if self.ticks_in_phase >= limit {
                self.transition();
            }
        }
        self.current
    }

    pub fn transition(&mut self) {
        self.current = match self.current {
            TrainingPhase::Phase1 => TrainingPhase::Phase2,
            TrainingPhase::Phase2 => TrainingPhase::Phase3,
            TrainingPhase::Phase3 => TrainingPhase::Phase4,
            TrainingPhase::Phase4 => TrainingPhase::Phase5,
            TrainingPhase::Phase5 => TrainingPhase::Phase5, // terminal
        };
        self.ticks_in_phase = 0;
    }
}
```

**Placement:** `sokm-ha` crate. The scheduler is application logic, not a kernel
primitive. It coordinates `HaGrnnMemory` + `phase3_pass` + emotion gating.

---

### Gap 5: Attention level (Eq 9.1)

**What Hoya specifies:**
```
attention = m / (M_STM − m)
```
`m` = number of active STM kernels. Ratio of active to inactive STM slots.

**What sokm-core has:**
`Stm::len()` returns `m`. `Stm` has a `capacity` field (= `M_STM`). The ratio
is not computed anywhere.

**Design:**

This is a one-liner that belongs as a free function or `Stm` method:

```rust
/// Attention level. [Hoya Eq 9.1]
/// Returns m / (M_STM - m). Returns f64::INFINITY when m == M_STM (full STM).
pub fn attention_level(stm: &Stm) -> f64 {
    let m = stm.len() as f64;
    let capacity = stm.capacity() as f64;
    let inactive = capacity - m;
    if inactive == 0.0 {
        f64::INFINITY
    } else {
        m / inactive
    }
}
```

**Placement:** `sokm-kernel::stm` or `sokm-ha`. Trivial to add. Requires exposing
`Stm::capacity()` as a public method (currently `capacity` is a private field).

---

### Gap 6: Sensation module — M-SSP (Eqs 6.7–6.9)

**What Hoya specifies:**
Subspace projection preprocessing before kernel scoring:
```
Y = X · V_s · V_s^T                          (basic SSP)
X^(j)(k) = [P · X^(j)(k-1) · V_s^(j)(k-1) · V_s^(j)(k-1)^T ; x^(j-1)(k)]  (M-SSP with reuse)
X^(j)(k) = X^(j-1)(k) · V_s^(j-1)(k) · V_s^(j-1)(k)^T                      (M-SSP without reuse)
```
Multi-scale subspace projection — dimensionality reduction before the kernel layer.

**What sokm-core has:**
`KernelGraph::tick` takes raw `&[f64]`. No preprocessing layer exists. The caller
is responsible for any feature extraction.

**Design:**

M-SSP is a **preprocessing stage**, not a kernel primitive. It belongs in a
separate module that transforms raw input before passing to `KernelGraph`.

```rust
/// Subspace projection. [Hoya Eq 6.7]
/// Y = X · V_s · V_s^T
/// `v_s`: projection matrix columns, shape (d_in, d_sub).
pub fn subspace_project(x: &[f64], v_s: &[Vec<f64>]) -> Vec<f64> {
    // project x onto subspace spanned by v_s columns, then reconstruct
    let d_sub = v_s.len();
    let mut coords = vec![0.0f64; d_sub];
    for (j, v) in v_s.iter().enumerate() {
        coords[j] = x.iter().zip(v).map(|(xi, vi)| xi * vi).sum();
    }
    // reconstruct: Y = Σ_j coords[j] * v_s[j]
    let d_in = x.len();
    let mut y = vec![0.0f64; d_in];
    for (j, v) in v_s.iter().enumerate() {
        for (yi, vi) in y.iter_mut().zip(v) {
            *yi += coords[j] * vi;
        }
    }
    y
}
```

**Note:** `V_s` (the projection basis) must be learned or provided externally.
Hoya does not specify how `V_s` is obtained — PCA, random projection, or domain
knowledge. This is a significant open question. The projection function itself is
trivial; the basis learning is not.

**Placement:** `sokm-ha` or a standalone `sokm-sensation` crate if M-SSP becomes
a significant component. Not in `sokm-kernel` — it is a preprocessing concern.

---

### Gap 7: Emotion → action mapping

**What Hoya specifies:**
The emotion state gates output selection in Phase 5. The attentive condition
(`is_attentive`) determines whether the system is in a state to produce reliable
output. The mapping from emotion state to concrete action is described structurally
but not formalised with equations.

**What sokm-core has:**
`is_attentive` is implemented. `salience` scores are computed when `alpha > 0`.
The link from salience/attentive state to output selection is not implemented —
it is left to the caller.

**Design:**

This gap cannot be closed without domain knowledge. The action space is
application-specific. What can be provided is a **gating utility**:

```rust
/// Emotion-gated output selection. [Hoya Phase 5, INFERRED]
///
/// Returns `Some(output)` when the system is attentive and salience scores
/// are available. Returns `None` when not attentive — caller should defer
/// or use a fallback.
///
/// `candidates`: (kernel_idx, raw_output_value) pairs.
/// `salience`: per-kernel salience scores from EmotionalTickReport.
pub fn gated_output(
    candidates: &[(usize, f64)],
    salience: &[f64],
    attentive: bool,
) -> Option<(usize, f64)> {
    if !attentive || salience.is_empty() {
        return None;
    }
    candidates
        .iter()
        .max_by(|&(i, _), &(j, _)| {
            let si = salience.get(*i).copied().unwrap_or(0.0);
            let sj = salience.get(*j).copied().unwrap_or(0.0);
            si.partial_cmp(&sj).unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()
        .map(|(idx, val)| (idx, val))
}
```

**Placement:** `sokm-ha`. This is application orchestration, not a primitive.

---

## Proposed new crate: `sokm-ha`

All gaps above (except Gap 5 which is trivial) require orchestration logic that
sits above the existing crates. Rather than polluting `sokm-kernel` or
`sokm-emotion` with application-level concerns, a new crate `sokm-ha` collects
the HA-GRNN-specific layer.

```
sokm                  (link layer)
sokm-kernel           (KernelGraph, KernelStore — unchanged)
sokm-emotion          (EmotionalKernelGraph — unchanged)
sokm-multimodal       (GestaltKernelGraph — unchanged)
sokm-ha               (new)
  depends on:
    sokm-kernel
    sokm-emotion
  exports:
    HaGrnnMemory      (Gap 2 — multi-layer LTM structure)
    ltm_weight()      (Gap 1 — v_i weight schedule)
    ha_grnn_output()  (Gap 1 — weighted-max combiner)
    phase3_pass()     (Gap 3 — self-evolution)
    PhaseScheduler    (Gap 4 — 5-phase training)
    attention_level() (Gap 5 — Eq 9.1)
    subspace_project()(Gap 6 — M-SSP, basic form)
    gated_output()    (Gap 7 — emotion-gated selection)
```

No existing crate is modified. `sokm-ha` is additive.

---

## What remains genuinely open (Hoya does not specify)

These cannot be implemented without design decisions beyond what the book provides:

| Open question | Impact |
|---|---|
| How many Phase 3 passes to run | Convergence criterion unknown |
| What `e_target` to use during Phase 3 | Self-evolution emotion target undefined |
| How `V_s` (M-SSP basis) is learned | Preprocessing basis acquisition unspecified |
| Exact definition of `o_LTMi` in Eq 10.3 | Output layer input undefined |
| How LTM2/LTM3 instances are created for new classes | Dynamic class discovery unspecified |
| Emotion → action mapping | Application-specific, no formula |

These are recorded here so they are not forgotten when `sokm-ha` is implemented.
Each requires an explicit design decision and a `[INFERRED]` tag in the code.
