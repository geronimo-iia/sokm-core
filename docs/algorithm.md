# SOKM Algorithm Reference

Core algorithm for the Self-Organizing Kernel Machine, as implemented in `sokm`, `sokm-kernel`, and `sokm-emotion`.
Equations reference Hoya (2005) — *Artificial Mind System: Kernel Memory Approach*, Springer.

Upper-layer algorithms (multimodal, episodic memory) are out of scope for this workspace.

## 1. Kernel Activation [Eq 3.8]

Gaussian:

```
K_i(x) = exp(-‖x − c_i‖² / σ_i²)
```

`c_i` = centroid, `σ_i` = bandwidth. Result ∈ (0,1]. Equals 1.0 when `x == c_i`.

Compact approximation [Eq 3.10] — cheaper, finite support:

```
K_i(x) = (1 − ‖x − c‖² / (q · σ²))²   if ‖x − c‖² < q · σ²
        = 0.0                             otherwise
```

`q = 2.67` — Hoya's only concrete numeric constant.

Code: `activation::gaussian`, `activation::compact` in `sokm-kernel`.

`KernelConfig::activation_fn: ActivationFn` selects between the two at construction time.
`ActivationFn::Gaussian` (default) — exact Hoya. `ActivationFn::Compact` — cheaper polynomial,
removes `exp()` per kernel; beneficial at large N×D. See `docs/configuration.md` for the field.

## 2. Growth Rule [Hoya Step 2.1]

New kernel added only when no existing kernel is excited. A kernel is excited if:
- direct activation `K_i(x) >= θ_k`, OR
- propagated activation `spread_i >= θ_k`

`should_grow_direct` — direct check only, no edge access. For ECS callers.
`KernelGraph::tick` — full check: direct + propagated. The correct Hoya check.

**Theoretical grounding (RKHS approximation bound):**
The novelty-gated insertion strategy (`score < θ_k` → grow) is a sparse online
kernel method. From Csató & Opper 2002 and Engel et al. 2004:

```
Approximation error ≤ O(θ_k)     [RKHS norm]
Support set size    ≤ O(1/θ_k²)  [worst case]
```

Lower `θ_k` → smaller approximation error, more kernels. Higher `θ_k` → coarser
approximation, fewer kernels. Set `θ_k` based on desired approximation quality,
not by trial and error. The O(1/θ_k²) ceiling is the theoretical maximum kernel
count for a given `θ_k` — empirical steady-state is typically well below it.

Note: this bound characterises geometric coverage of the kernel set in the RKHS.
It does not bound associative retrieval quality — Hebbian edge strengthening
post-insertion is not covered by this framework. See `docs/theory.md` for full analysis.

## 3. Hebbian Decay [Eq 4.1]

Applied every tick before strengthen:

```
w *= exp(-ξ)
```

Exponential decay, not linear. `ξ = xi` in `SokmConfig`.

`tick()` accepts a `DecayMode` argument that controls whether this step (and strengthen + prune) runs:

| `DecayMode` | Behaviour |
|-------------|-----------|
| `Apply` | Normal: decay → strengthen → prune |
| `Skip` | Skip decay and prune; strengthen still runs. Use for bulk import where temporal decay is meaningless |
| `Freeze` | Exit immediately — no decay, no strengthen, no prune. Use for inference-time read-only ticks |

## 4. Strengthen [Eqs 4.6–4.7]

Co-activated same-class kernel pairs strengthen their link:
- New edge: `w = w_init`
- Existing: `w += δ · score_a · score_b`, clamped to `w_max` [EXTENSION]

[EXTENSION]: Hoya Eq 4.7 specifies a fixed increment `w += δ`. The implementation
weights by the product of the two activation scores — weakly-activated pairs
strengthen more slowly than fully-activated pairs. Intentional extension beyond Hoya.

`sokm` is class-agnostic — caller (`KernelGraph::tick`) pre-filters to same-class pairs before calling `sokm::tick`.

## 5. Prune

Two sequential phases per tick:

1. Weight threshold: remove edges where `w < min_weight`
2. Inactivity extinction: remove edges where `(tick − last_active) > p1`

## 6. Propagation

Two forms with different semantics.

### Binary [Eq 4.4] — construction path

```
I_i = 1 if K_i(x) >= θ_k, else 0
spread[j] += γ · w_ij · I_i
```

Only `θ_k`-fired kernels contribute. Uniform signal — score not scaled.
Used in: `KernelGraph::tick` dense scratch loop, `sokm::propagate`, `KernelGraph::propagate`.

### Soft / Graded [Eq 4.3] — retrieval path

```
spread[j] += γ · w_ij · K_i(x)
```

All kernels with `K_i(x) > 0` contribute proportional to score. Partial activations propagate.
Used in: `sokm::propagate_soft`, `KernelGraph::propagate_soft`.

Construction uses binary to match Hoya's growth gating — threshold is a hard gate. Retrieval uses soft to produce a graded similarity landscape even when no single kernel scores `>= θ_k`.

## 7. tick() — Full Construction Loop

Order per Hoya Step 2.1:

1. Compute direct scores: `score_i = K_i(x)` for all `i`
2. Build `fired` (score `>= θ_k`) — for binary propagation [Eq 4.4]
3. Build `direct_activated` (score `> 0.0`, with score) — for strengthen [Eqs 4.6–4.7]
4. Compute `spread` via dense scratch buffer (binary form, iterates `fired`)
5. Growth check: if no kernel has `score_i >= θ_k` AND no kernel has `spread_i >= θ_k` → grow
6. Best-match: kernel with highest direct score; increment its excitation ε
7. STM update with best-match index [p.164]
8. Filter `direct_activated` to same-class pairs → `sokm::tick` (decay + strengthen + prune)
9. Label inheritance pass [Hoya §4.3]: unlabelled kernels co-activated with a labelled kernel
   increment a coactivation counter; when counter reaches `label_inherit_threshold` the
   unlabelled kernel inherits the label. Disabled by default (`label_inherit_threshold = None`).
10. Kernel extinction [Hoya Rule 3]: kernels inactive for more than `p1_kernel` ticks are
    marked extinct and score 0.0 on all future ticks. Disabled by default (`p1_kernel = None`).

`fired` and `direct_activated` both derive from `scores` — gaussian computed once, not twice.

## 8. Short-Term Memory [p.164, Eq 10.5]

Capacity-bounded working memory. Eviction target: kernel with lowest excitation count ε. (Hoya describes "LIFO-like" behaviour — the mechanism is min-ε eviction.)

Blend output [Eq 10.5]:

```
o_STM[i] = λ · c_k[i] + (1 − λ) · x[i]
```

`c_k` = best-match centroid, `x` = current input.

## 9. Parameters

| Param | Symbol | Default | Config |
|---|---|---|---|
| Growth threshold | θ_k | 0.1 | `KernelConfig` |
| Initial bandwidth | σ_0 | 1.0 | `KernelConfig` |
| STM blend | λ | 0.7 | `KernelConfig` |
| Compact ratio | q | **2.67** | `KernelConfig` — Hoya's only concrete constant |
| STM capacity | N_{s,max} | 16 | `KernelConfig` |
| Label inherit threshold | — | `None` (disabled) | `KernelConfig` |
| Kernel inactivity extinction | p1_kernel | `None` (disabled) | `KernelConfig` |

**p1_kernel guidance:** Disabling extinction (`None`) is safe only when the
input distribution is known to be finite and bounded — kernel count then converges
naturally. On open-ended streams, `None` causes unbounded kernel growth. Recommended
ranges: `p1_kernel = Some(10_000)` (conservative, full approximation quality);
`p1_kernel = Some(500)` (aggressive, lower memory, risk of re-insertion on recurring patterns).
See `docs/theory.md` for the theoretical basis.
| Decay constant | ξ | 0.01 | `SokmConfig` |
| Propagation attenuation | γ | 0.9 | `SokmConfig` |
| Edge inactivity extinction | p1 | `None` (disabled) | `SokmConfig` |
| Initial link weight | w_init | 0.1 | `SokmConfig` |
| Link weight ceiling | w_max | 1.0 | `SokmConfig` |
| Strengthen increment | δ | 0.05 | `SokmConfig` |
| Weight prune floor | min_weight | 0.001 | `SokmConfig` |

All parameters except `q` require calibration against experiments — Hoya provides no concrete values for them.

## 10. Emotion Module [Hoya Eqs. 10.6, 10.7, 10.8; pp. 212–221]

Implemented in `sokm-emotion`. Wraps `KernelGraph` — zero changes to `sokm-kernel` internals.

### Per-kernel emotion variables [Eq. 10.8]

Each kernel `i` holds two variables `[e_i^1, e_i^2]` initialised to `[0, 0]`.
Only the best-matching kernel (the one that fired) updates its vars each tick:

```
e_i^j(n+1) = e_i^j(n) + λ_e × (e_target^j − e_i^j(n))
```

`e_target` — caller-supplied emotional valence of the current input.
`λ_e` — blend rate (`EmotionConfig::lambda_e`, default 0.1).

### Global emotion state [Eq. 10.6]

2D state `(E₁, E₂)` updated every tick from all kernels with score > 0:

```
E_i(n+1) = decay × E_i(n) + Σ_j  e_i^j · K_j(x)     [base: decay = 1.0]
```

`decay = policy.decay_factor()`:
- `IdentityPolicy` → 1.0 (exact Hoya, compiler eliminates the multiply)
- `DecayPolicy` → configurable `< 1.0`

Scores `K_j(x)` are reused from `KernelTickReport::scores` — no second gaussian scan.

### Attentive condition [Eq. 10.7]

```
attentive ⟺  Σ_i |E_i − E_i*| ≤ θ_E
```

`E_i*` — optimal emotion state (`EmotionConfig::optimal`, default `(0, 0)`).
`θ_E` — threshold (`EmotionConfig::theta_e`, default 1.0).

### Policy [INFERRED]

Hoya gives no bounding rule. Three implementations:

| Policy | `decay_factor()` | `apply()` | Source |
|--------|-----------------|-----------|--------|
| `IdentityPolicy` | 1.0 | passthrough | [DIRECT] |
| `ClampPolicy` | 1.0 | clamp E₁∈[−3,3], E₂∈[−2,2] | [INFERRED] |
| `DecayPolicy` | configurable | clamp after decay | [INFERRED] |

### Salience [INFERRED]

Per-kernel multiplier for emotion-weighted recall:

```
salience_i = max(0,  1 + α · (e_i^1 · E₁ + e_i^2 · E₂))
```

`α = 0.0` → emotion has no effect on recall (default). Defined in `sokm_emotion::query::salience`.

### Emotion parameters

| Param | Symbol | Default | Config |
|---|---|---|---|
| Blend rate | λ_e | 0.1 | `EmotionConfig` |
| Attentive threshold | θ_E | 1.0 | `EmotionConfig` |
| Optimal state | E_i* | (0, 0) | `EmotionConfig` |
| Salience scale | α | 0.0 (disabled) | `EmotionConfig` |

All defaults require empirical calibration — Hoya provides no concrete values.

## 11. Cross-modal equations [INFERRED]

Cross-modal propagation extends Hoya Eqs. 4.1, 4.3, 4.7 across modality boundaries.
Not a verbatim Hoya theorem — labelled [INFERRED].

Two implementations in `sokm-multimodal`:
- `GestaltKernelGraph` — hard-coded two-modality fast path
- `ModalNetwork` — N-modality generalisation; same equations, arbitrary directed topology

**Cross-modal soft propagation** (modal1 → modal2):
`modal2[j] += γ · w_ij · score_i`  for all i where score_i > 0.
[Hoya Eq. 4.3 applied cross-modally] [INFERRED]

**Cross-modal Hebbian strengthen**: δ added to w_ij when modal1[i] and modal2[j]
co-activate (same class label). First co-activation creates edge at w_init.
[Hoya Eq. 4.7 applied cross-modally] [INFERRED]

**Asymmetry with intra-modal:** Cross-modal uses fixed δ (no score-product weighting).
Intra-modal uses `δ · score_a · score_b` [EXTENSION]. Rationale: cross-modal edges
bind concepts across modalities — the co-occurrence event is the binding signal.
Activation strength is already encoded in each modality's intra-modal graph;
score-product weighting would double-penalize weak cross-modal activations. Intentional.

**Cross-modal decay**: all edge weights multiplied by `exp(-ξ)` each tick.
[Hoya Eq. 4.1 applied cross-modally] [INFERRED]

**Inactivity pruning**: edge (i,j) removed if `current_tick - last_active > p1`.
[Hoya Rule 3] [INFERRED]

## 12. merge_similar — Kernel Consolidation [EXTENSION]

Greedy O(n²) scan. For each kernel `i` (ascending), if not yet merged:
scan all `j > i` (not yet merged). If `dist(c_i, c_j) < threshold`, merge `j` into `i`:

- **Centroid**: edge-weight-weighted average of `c_i` and `c_j`
- **Sigma**: `max(σ_i, σ_j, dist/2)`
- **Edges**: all edges from `j` transferred to `i`, clamped to `w_max`

After the full scan, one `compact()` pass removes all merged-out (extinct) kernels.

```
merge_i(x) = Σ_k  w_k · c_k  /  Σ_k w_k    where k ∈ {i, j}
σ_merged   = max(σ_i, σ_j, ‖c_i − c_j‖ / 2)
```

`KernelGraph::merge_similar(threshold, w_max) -> usize` — merge count.
`KernelGraph::merge_similar_with_map(threshold, w_max) -> (usize, Vec<Option<usize>>)` — merge count + compaction map.

**Threshold derivation** (from `docs/theory.md` §2):
For a desired overlap fraction `f` between two Gaussian kernels at distance `d`:
```
threshold = σ * sqrt(-2 * ln(f))
```
Conservative default: `threshold = theta_k`. See `docs/configuration.md` for `MergeSimilarConfig`.

## 13. maintain() — Maintenance Lifecycle [EXTENSION]

`tick()` is the hot path. `compact()` and `merge_similar()` do NOT belong in it.
`maintain()` is caller-driven: call between ticks, every N ticks, after a training phase,
or before checkpointing.

```
maintain(cfg) = compact() → merge_similar(threshold, w_max) → compact()
```

The pre-merge compact removes extinct kernels before the merge scan (cheaper O(n²)).
The post-merge compact removes merged-out kernels.

`maintain_with_map(cfg) -> Vec<Option<usize>>` returns the composed index map M1∘M2:
- M1 = pre-merge compact map
- M2 = post-merge compact map

Composition: `map[old_i] = M2[M1[old_i]]`.

**`ModalNetwork::maintain()`** drives `maintain()` across all modalities then reindexes
all cross edges with the composed maps. See `docs/composition.md` and `docs/cross-modal.md`.

Trait surface:

| Type | Method | Notes |
|------|--------|-------|
| `Modality` | `maintain(&mut self) -> Vec<Option<usize>>` | Trait method; all adapters implement |
| `ConfiguredModality` | `maintain` | delegates to `KernelGraph::maintain` |
| `EmotionalConfiguredModality` | `maintain` | reindexes `EmotionStore` in lockstep |
| `EmotionalKernelGraph` | `maintain` | direct impl; emotion store reindexed |
| `GestaltKernelGraph` | `maintain_with_map(cfg) -> (map1, map2)` | both modalities + cross reindex |
| `ConfiguredGestaltModality` | `maintain` | wraps `GestaltKernelGraph::maintain_with_map` |
| `ModalNetwork` | `maintain()` | maintain all modalities + reindex cross edges |

Config: `KernelConfig::merge_similar: Option<MergeSimilarConfig>`. `None` = maintain skips merge.

## 14. Importance-Weighted Extinction [EXTENSION]

Standard kernel extinction (`p1_kernel`) is purely age-based: any kernel inactive for more
than `p1_kernel` ticks is marked extinct. This discards kernels uniformly by time, with no
regard for how much associative structure they have accumulated.

`compact_with_importance(hints, current_tick, importance_threshold)` adds a caller-supplied
importance signal:

```
age_i = current_tick − birth_tick_i
if hints[i] / age_i < importance_threshold  →  mark kernel i extinct
compact()  →  remove all extinct kernels
```

`hints[i]` is a caller-computed importance score for kernel `i` (e.g. edge weight sum,
activation frequency, salience score). The ratio `hints[i] / age_i` is the importance
per tick of life. Kernels that have not justified their existence through accumulated
importance are extincted.

**`birth_tick`:** every `KernelUnit` records the tick at which it was grown. It is set
once at growth time and never changed. Age is always `current_tick − birth_tick`.

**`KernelConfig::importance_threshold: Option<f64>`** — when `Some(t)`, age-only extinction
in `tick()` is disabled and `compact_with_importance` uses `t` as the threshold. `None`
(default) disables importance-weighted extinction and restores backward-compatible behaviour.

**Signature:**
```rust
KernelGraph::compact_with_importance(
    hints: &[f64],
    current_tick: u64,
    importance_threshold: f64,
) -> Vec<Option<usize>>
```

Returns the index remapping map (same contract as `compact_with_map`).

This is an [EXTENSION] — Hoya does not specify an importance signal for extinction.

## 15. Adaptive σ Update [Hoya §3.4]

Each time a kernel wins the activation competition (best match, `grew=false`), its
bandwidth σ drifts toward the Euclidean distance between the input and the centroid:

```
σ_i ← σ_i + α · (‖x − c_i‖ − σ_i)
```

This is an EMA of activation distances with learning rate α ∈ (0, 1). After many
activations, σ_i converges to the mean activation distance — the natural scale of the
cluster the kernel represents.

**Properties:**
- Dense cluster → inputs land close to centroid → σ shrinks → tighter discrimination
- Sparse cluster → inputs land far → σ grows → broader coverage
- New kernel starts at `sigma_0` and self-calibrates; no update on the grow tick
- Fully local — each kernel adapts independently, no global pass required

**σ floor:** `KernelConfig::sigma_min` clamps σ after each update. Default `0.0` = no
floor. Set `sigma_0 * 0.1` to prevent near-zero σ in very dense clusters.

**Configuration:**
- `KernelConfig::sigma_lr: Option<f64>` — `None` (default) = disabled. `Some(α)` enables.
- `KernelConfig::sigma_min: f64` — floor; default `0.0`.

**SIMD path:** `sigmas_cache[i]` updated in-place after each adaptation — no full rebuild.

Code: `KernelGraph::tick`, guarded `if !grew`, in `sokm-kernel/src/graph.rs`.

## Reference

Tetsuya Hoya (2005), *Artificial Mind System: Kernel Memory Approach*, Springer.
Equations 3.8, 3.10, 4.1, 4.3–4.7, 10.5, 10.6, 10.7, 10.8; §3.4, §4.3; pp. 40–99, 164, 212–221.
