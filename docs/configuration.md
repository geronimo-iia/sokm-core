# Configuration Reference

All config structs implement `Default`, `Clone`, `serde::Serialize/Deserialize`, and a `validate()` method.
Call `validate()` before the first tick — defaults are valid; hand-tuned values may not be.

## SokmConfig — Hebbian link layer (`sokm`)

Controls decay, strengthen, prune, and propagation for intra-modal edges.

| Field | Type | Default | Constraint | Notes |
|-------|------|---------|------------|-------|
| `xi` | `f64` | `0.01` | `> 0` | Decay rate: `w *= exp(-xi)` per tick [Eq 4.1]. Higher = faster forgetting. |
| `delta` | `f64` | `0.05` | `> 0` | Strengthen increment per co-activation [Eq 4.6–4.7]. |
| `w_init` | `f64` | `0.1` | `> 0, <= w_max` | Initial weight on first strengthen. |
| `w_max` | `f64` | `1.0` | `> 0` | Weight ceiling [Eq 4.7]. |
| `min_weight` | `f64` | `0.001` | `> 0` | Prune floor — edges below this are removed. **Warning** if `>= w_max`. |
| `gamma` | `f64` | `0.9` | `(0, 1]` | Propagation attenuation [Eq 4.3]. |
| `p1` | `u64` | `100` | `> 0` | Edge inactivity extinction — prune after `p1` ticks inactive [Rule 3]. |

**Calibration notes:**
- `xi` and `p1` together control memory duration. Low `xi` + high `p1` = long retention. High `xi` + low `p1` = aggressive forgetting.
- `min_weight` warning fires when `min_weight >= w_max` — all edges would be pruned immediately on formation.
- `p1` boundary is `>` not `>=`: an edge survives through the p1-th inactive tick, pruned on the (p1+1)-th.

---

## KernelConfig — kernel layer (`sokm-kernel`)

Controls kernel growth, bandwidth, STM, and extinction.

| Field | Type | Default | Constraint | Notes |
|-------|------|---------|------------|-------|
| `theta_k` | `f64` | `0.1` | `(0, 1)` | Growth threshold — new kernel added when `max K_i(x) < theta_k` [Eq 3.8]. |
| `sigma_0` | `f64` | `1.0` | `> 0` | Initial bandwidth for new kernels. |
| `lambda` | `f64` | `0.7` | `[0, 1]` | STM blend weight: `o = lambda*c_k + (1-lambda)*x` [Eq 10.5]. |
| `q` | `f64` | `2.67` | `> 0` | Compact kernel cutoff ratio — Hoya's only concrete constant [Eq 3.10]. |
| `stm_capacity` | `usize` | `16` | `> 0` | STM size N_{s,max}. Eviction = min excitation count [p.164]. |
| `p1_kernel` | `Option<u64>` | `None` | `None` or `Some(> 0)` | Kernel inactivity extinction. `None` = disabled. |
| `label_inherit_threshold` | `Option<u32>` | `None` | `None` or `Some(> 0)` | Co-activation count for label inheritance [§4.3]. `None` = disabled. |
| `activation_fn` | `ActivationFn` | `ActivationFn::Gaussian` | — | Activation function: `Gaussian` (exact Hoya) or `Compact` (polynomial, no `exp()`). |
| `merge_similar` | `Option<MergeSimilarConfig>` | `None` | `None` or valid config | Kernel consolidation for `maintain()`. `None` = maintain skips merge. |
| `importance_threshold` | `Option<f64>` | `None` | `None` or `Some(> 0)` | Importance-weighted extinction threshold. `None` = age-only (default). See below. |
| `sigma_lr` | `Option<f64>` | `None` | `None` or `Some(α ∈ (0,1))` | Adaptive σ learning rate [Hoya §3.4]. `None` = disabled. `Some(0.05–0.1)` enables EMA. See `docs/algorithm.md` §15. |
| `sigma_min` | `f64` | `0.0` | `>= 0` | Floor for σ after adaptive update. Respected only when `sigma_lr` is `Some`. Typical: `sigma_0 * 0.1`. |

**Calibration notes:**
- `theta_k` controls granularity. Low `theta_k` (e.g. `0.01`) → fine-grained, many kernels. High `theta_k` (e.g. `0.5`) → coarse, fewer kernels.
- `sigma_0` should match the typical inter-class distance in the input space. For unit-normalised inputs, `sigma_0 = 1.0` is a safe start.
- `p1_kernel = None` is safe only when the input distribution is finite and bounded — kernel count converges naturally. On open-ended streams, use `Some(n)` to prevent unbounded growth. Practical ranges: `Some(10_000)` conservative, `Some(500)` aggressive. See `docs/theory.md` for the capacity bound.
- `label_inherit_threshold = Some(3)` is a reasonable start — a kernel co-activates 3 times with a labelled kernel before inheriting. Lower = faster propagation, higher = stricter.

**Capacity-based defaults (D=8, unit-sphere inputs):**

Empirical capacity curve from `examples/capacity_experiment.rs` — max patterns
recallable at R@1 > 0.90. Full analysis in `docs/theory.md` §2.

| Use case | `sigma_0` | `theta_k` | Max capacity |
|---|---|---|---|
| Current default | 1.0 | 0.1 | 512+ (near-unbounded, low discrimination) |
| Discriminative memory | 0.5–0.6 | 0.10–0.15 | 512+, meaningful kernel boundaries |
| Compact representation | 0.6 | 0.20 | 512+, lower kernel count |
| High-precision recall | 0.7 | 0.25 | 512+, good σ/θ_k balance |

For D > 8, fixed `sigma_0` becomes unreliable — nearest-neighbour distances
concentrate and capacity degrades. Enable the Hoya §3.4 σ update rule with
`sigma_lr: Some(α)` (see the field below) and optionally set `sigma_min: sigma_0 * 0.1`.

### ActivationFn

```rust
pub enum ActivationFn {
    Gaussian,  // K_i(x) = exp(-‖x−c‖² / σ²)         — exact Hoya [Eq 3.8]
    Compact,   // K_i(x) = (1 − ‖x−c‖² / (q·σ²))²   — cheaper, finite support [Eq 3.10]
}
```

`Compact` removes the `exp()` call per kernel — meaningful at large N×D. Use `Gaussian` for
correctness parity with Hoya; use `Compact` when profiling confirms `exp()` is a bottleneck
(55% self-time at 10k×512d). See `docs/algorithm.md` §1.

### MergeSimilarConfig

Controls `KernelGraph::merge_similar` — the kernel consolidation step invoked by `maintain()`.
`None` (default) skips the merge step entirely.

```rust
pub struct MergeSimilarConfig {
    pub threshold: f64,  // merge kernels whose centroids are within this distance
    pub w_max: f64,      // transferred edge weights clamped to this ceiling
}
```

| Field | Type | Default | Constraint | Notes |
|-------|------|---------|------------|-------|
| `threshold` | `f64` | — | `> 0` | Centroid distance threshold. Kernels with `dist(c_i, c_j) < threshold` are merged. |
| `w_max` | `f64` | — | `> 0` | Edge weight ceiling for transferred edges after merge. |

### importance_threshold — importance-weighted extinction

When `Some(t)`, age-only extinction in `tick()` is disabled. Instead, `compact_with_importance()`
marks kernel `i` extinct when `importance(i) / age(i) < t`, where:

```
importance(i) = excitation(i) * (1.0 + intra_edge_sum(i) + cross_edge_sum(i))
age(i)        = current_tick - birth_tick(i) + 1
```

`excitation` is the lifetime activation count. `intra_edge_sum` is the sum of all intra-modal
edge weights incident to kernel `i`. `cross_edge_sum` is injected by `ModalNetwork::compact()`
from `CrossEdgeStore` — zero when called outside a `ModalNetwork`.

**Calibration (D=8, 10-class synthetic task, `sigma_0=0.5`, `theta_k=0.15`):**

| `importance_threshold` | Effect | R@1 |
|------------------------|--------|-----|
| `None` (default) | age-only, B23 baseline | 0.963 |
| `Some(0.05–0.10)` | mild pruning, retrieval quality expected to hold | not yet measured |
| `Some(0.3)` | too aggressive — m1 collapsed to 1 kernel | 0.120 |

Calibrate against the importance score distribution of your trained network before setting
a threshold. A safe starting point: run `compact_with_importance` with a very low threshold
(`Some(0.01)`) and observe how many kernels are removed. Increase gradually.

`importance_threshold` requires `compact_with_importance()` to be called explicitly between
ticks — it does not fire automatically inside `tick()`. Use `ModalNetwork::compact(idx)` which
computes cross-edge hints and calls `compact_with_importance` internally.

**Threshold derivation:** for a desired overlap fraction `f` between two Gaussian kernels:
```
threshold = σ * sqrt(-2 * ln(f))
```
Conservative default: set `threshold = theta_k`. This merges only kernels whose Gaussian overlap
already exceeds `theta_k`. See `docs/theory.md` §2 for the capacity curve context.

**Merge rule:**
- Centroid: edge-weight-weighted average of `c_i` and `c_j`
- Sigma: `max(σ_i, σ_j, dist/2)`
- Edges from `j` transferred to `i`, clamped to `w_max`

See `docs/algorithm.md` §12 for the full merge algorithm.


## EmotionConfig — emotion layer (`sokm-emotion`)

Controls per-kernel emotion variables, global state, and the attentive condition.

| Field | Type | Default | Constraint | Notes |
|-------|------|---------|------------|-------|
| `lambda_e` | `f64` | `0.1` | `[0, 1]` | Emotion blend rate: `e += lambda_e * (e_target - e)` [Eq 10.8]. |
| `theta_e` | `f64` | `1.0` | `> 0` | Attentive condition threshold [Eq 10.7]. |
| `optimal` | `EmotionState` | `(0.0, 0.0)` | — | Target emotion state E_i* [Eq 10.7]. |
| `alpha` | `f64` | `0.0` | `>= 0, finite` | Salience scaling for emotion-weighted recall [INFERRED]. `0.0` = disabled. |

**Calibration notes:**
- `lambda_e` controls how quickly emotional colouring shifts. `0.1` = slow drift. `1.0` = immediate replacement.
- `theta_e` is the radius of the attentive zone around `optimal`. Larger = easier to be attentive.
- `alpha = 0.0` (default) disables salience scores entirely — `EmotionalTickReport::salience_scores` is always empty. Set `> 0.0` to enable emotion-weighted recall ranking.

### EmotionalGraphConfig

Bundles `SokmConfig + KernelConfig + EmotionConfig` for `EmotionalKernelGraph::tick`. `validate()` delegates to all three sub-configs.

```rust
let cfg = EmotionalGraphConfig {
    sokm: SokmConfig::default(),
    kernel: KernelConfig::default(),
    emotion: EmotionConfig { lambda_e: 0.2, ..EmotionConfig::default() },
};
```


## GestaltConfig — cross-modal layer (`sokm-multimodal`)

Bundles `SokmConfig + KernelConfig + CrossSokmConfig` for `GestaltKernelGraph`. Both modalities share the same `sokm` and `kernel` configs.

```rust
let cfg = GestaltConfig {
    sokm: SokmConfig::default(),
    kernel: KernelConfig::default(),
    cross: CrossSokmConfig::default(),
};
```


## CrossSokmConfig — cross-modal edges (`sokm-multimodal`)

Independent Hebbian parameters for the cross-modal edge store. Same three-rule lifecycle as intra-modal, tuned separately.

| Field | Type | Default | Constraint | Notes |
|-------|------|---------|------------|-------|
| `gamma` | `f64` | `0.9` | `> 0` | Cross-propagation attenuation [Eq 4.3]. |
| `delta` | `f64` | `0.05` | `>= 0` | Strengthen increment per co-activation [Eq 4.7]. |
| `w_init` | `f64` | `0.1` | `<= w_max` | Initial weight on first strengthen. |
| `w_max` | `f64` | `1.0` | — | Weight ceiling [Eq 4.7]. |
| `min_weight` | `f64` | `0.001` | — | Prune floor [Rule 2]. |
| `xi` | `f64` | `0.01` | `>= 0` | Decay rate per tick [Eq 4.1]. `0.0` = no decay. |
| `p1` | `Option<u64>` | `None` | `None` or `> 0` | Cross-edge inactivity extinction [Rule 3]. `None` = disabled. |
| `require_class_match` | `bool` | `true` | — | Only strengthen when both kernels share a class label. |

**Calibration notes:**
- `require_class_match = true` (default) matches Hoya — cross-modal binding is class-supervised. Set `false` for unsupervised co-occurrence binding (experimental).
- Cross edges use fixed `delta` (no score-product weighting), unlike intra-modal edges. Rationale in `docs/decisions/0.4.0/modality-contract.md` §inferred cross-modal.
- Tune `CrossSokmConfig` independently of `SokmConfig` — cross-modal associations typically need slower decay (lower `xi`) and lower `p1` than intra-modal edges.


## Validation

Every config struct has a `validate() -> Result<_, _>` method. `GestaltConfig::validate()` and `EmotionalGraphConfig::validate()` delegate to all sub-configs.

```rust
SokmConfig::default().validate().unwrap();
KernelConfig::default().validate().unwrap();
GestaltConfig::default().validate().unwrap();
EmotionalGraphConfig::default().validate().unwrap();
```

`SokmConfig` also has `warnings() -> Vec<SokmConfigWarning>` for non-fatal but suspicious configurations (currently: `min_weight >= w_max`).
