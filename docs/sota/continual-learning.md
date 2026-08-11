# Continual Learning — Progressive Networks, PackNet, EWC

## Sources

**EWC:** Kirkpatrick et al. 2017 — "Overcoming catastrophic forgetting in neural networks"  
arXiv: https://arxiv.org/abs/1612.00796  
DOI: https://doi.org/10.1073/pnas.1611835114

**Progressive Neural Networks:** Rusu et al. 2016 — "Progressive Neural Networks"  
arXiv: https://arxiv.org/abs/1606.04671

**PackNet:** Mallya & Lazebnik 2018 — "PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning"  
arXiv: https://arxiv.org/abs/1711.05769

**Review:** Parisi et al. 2019 — "Continual Lifelong Learning with Neural Networks: A Review"  
arXiv: https://arxiv.org/abs/1802.07569

---

## The problem these methods solve

Standard neural networks suffer **catastrophic forgetting**: training on task B overwrites weights learned for task A. The network cannot retain both. This is the central problem of continual learning.

Three dominant approaches:

**EWC (Elastic Weight Consolidation)**  
Adds a regularisation term to the loss that penalises changes to weights that were important for previous tasks. Importance is measured by the Fisher information matrix diagonal. Weights important for task A are "elastic" — they resist change during task B training.

**Progressive Neural Networks**  
Freeze the network after each task. Add a new column of neurons for each new task, with lateral connections to all previous columns. Knowledge transfers forward (new task can read old representations) but never backward (old tasks are never modified). Capacity grows linearly with tasks.

**PackNet**  
Train on task A, prune unimportant weights, freeze the pruned weights, retrain remaining weights on task B. Iteratively packs multiple tasks into a fixed-capacity network. Capacity is finite — eventually the network is full.

---

## Why sokm does not have this problem

sokm avoids catastrophic forgetting **by construction**, not by regularisation:

1. **Kernels are localised**: each kernel is a Gaussian centred at a point in input space. A new input activates only nearby kernels. Distant kernels are unaffected. There is no global weight matrix to overwrite.

2. **Growth instead of overwrite**: when a new pattern is sufficiently different from all existing kernels (`score < theta_k`), a new kernel is grown. The old kernels are untouched. This is structurally equivalent to Progressive Neural Networks — new capacity is added rather than old capacity reused.

3. **Extinction instead of pruning**: kernels that are never activated for `p1_kernel` ticks are marked extinct. This is structurally equivalent to PackNet's pruning step — unused capacity is reclaimed. The difference: sokm's extinction is automatic and continuous, PackNet's pruning is manual and task-boundary-triggered.

4. **Hebbian edges are additive**: strengthening an edge between kernels i and j does not weaken any other edge. The Hebbian update is purely local and additive (up to `w_max`). No global interference.

---

## What sokm can learn from this literature

### From EWC: importance-weighted extinction

EWC's Fisher information diagonal measures how important each weight is to previously learned tasks. sokm's extinction rule uses only recency (`last_activated`). A richer extinction criterion would weight kernels by their connectivity — a kernel with many strong Hebbian edges is more important to the associative structure than an isolated kernel, even if both have the same last-activation time.

Concretely: `importance(i) = sum of edge weights incident to kernel i`. Extinction fires when `recency_score(i) * importance(i) < threshold`. This is a one-line change to the extinction check and would prevent the accidental extinction of hub kernels that are rarely directly activated but are structurally central.

This is worth adding to `docs/improvements/` as a future item.

### From Progressive Networks: modality isolation

Progressive Networks freeze old columns when adding new tasks. sokm's `ModalNetwork` already does this implicitly — adding a new modality does not affect existing modalities. But the cross-edge store between modalities is not frozen. If modality A and modality B have trained cross-edges, and modality C is added and connected to A, the A→B edges are unaffected. This is the correct behaviour and it is already implemented.

The Progressive Networks framing confirms that sokm's modality-as-column architecture is theoretically sound for continual multi-modal learning.

### From PackNet: capacity management

PackNet's core insight is that a fixed-capacity network can hold multiple tasks if unused capacity is identified and reclaimed. sokm's kernel extinction is the continuous analogue. The PackNet literature gives empirical guidance on when to trigger compaction: compact when the ratio of extinct kernels exceeds ~20–30% of total kernels. This is a practical heuristic for `sokm-rs`'s compaction scheduling.

---

## Quantitative comparison

The standard continual learning benchmark is **backward transfer** (how much does learning task B degrade task A performance) and **forward transfer** (how much does task A knowledge help task B).

For sokm:
- Backward transfer is theoretically zero by construction (localised kernels, no overwrite).
- Forward transfer is positive when task B inputs activate kernels grown for task A (shared structure).

This is a stronger guarantee than EWC (which only approximately preserves task A) and equivalent to Progressive Networks (which exactly preserves task A by freezing). The cost: sokm's capacity grows with the number of distinct patterns, while EWC and PackNet use fixed capacity.

---

## Relevance to the roadmap

Before Step 6 (HA-GRNN), the multi-layer LTM structure (LTM1/LTM2/LTM3) is a form of progressive network — each layer is a separate kernel graph that learns at a different timescale. The continual learning literature gives principled guidance on how to set the learning rates and capacity limits for each layer.
