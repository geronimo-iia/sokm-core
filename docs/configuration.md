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
concentrate and capacity degrades. Enable the Hoya §3.4 σ update rule instead.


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
