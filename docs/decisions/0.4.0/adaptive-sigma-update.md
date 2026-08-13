# Decision: Adaptive σ Update Rule [Hoya §3.4]

**Date:** 2026-08-13  
**Status:** Accepted

## Context

`KernelGraph` initialises every kernel with a fixed `sigma_0` from `KernelConfig`.
The bandwidth never changes after growth. This is a simplification of Hoya's full
algorithm, which specifies an adaptive σ update rule in §3.4.

The SNLI experiment (`docs/experiments/snli-cross-modal/`) confirmed the practical
consequence: at D=512 with fixed `sigma_0`, Gaussian scores compress into a narrow
range (intra-class ≈ 0.17, inter-class ≈ 0.05) and the novelty gate fires on nearly
every input, producing hundreds of kernels for 2 classes. The root cause is that a
single global `sigma_0` cannot adapt to the local geometry of the input distribution.

`docs/theory.md` §2 caveat 1 documents the theoretical basis: for D > 32,
nearest-neighbour distances concentrate and fixed `sigma_0` becomes unreliable.

## Decision

Implement Hoya §3.4 Eq 3.9 as an opt-in EMA update on the best-match kernel each tick:

```
σ_i ← σ_i + α · (‖x − c_i‖ − σ_i)
```

Two new fields on `KernelConfig`:
- `sigma_lr: Option<f64>` — `None` (default) disables the rule; `Some(α)` enables it
- `sigma_min: f64` — floor for σ after update; default `0.0`

## Design choices

**Opt-in via `Option<f64>`, not always-on.** Existing behaviour is preserved exactly
when `sigma_lr = None`. Users who do not set the field are unaffected. Always-on would
change the behaviour of every existing trained model and invalidate the capacity curve
in `docs/theory.md` §2.

**Best-match kernel only, not all activated kernels.** The kernel that wins the
activation competition is the one that best explains the input — it is the correct
kernel to adapt. Updating all kernels with score >= `theta_k` would cause σ drift from
weak peripheral activations, destabilising kernels that are not the primary explainer
of the input.

**`sigma_min` defaults to `0.0`.** A non-zero default (e.g. `sigma_0 * 0.1`) would
be a hidden behaviour change for users who set `sigma_lr` without reading the docs.
`0.0` is explicit: the floor is disabled unless the caller sets it. Calibration
guidance (`sigma_0 * 0.1` as a starting point) lives in `docs/configuration.md`.

**`!grew` guard — no update on the grow tick.** On a grow tick, the new kernel's
centroid is exactly `x`, so `‖x − c_i‖ = 0` and the update would immediately drive
σ toward 0 (or `sigma_min`). The kernel has not yet seen any activating inputs — its
σ should start at `sigma_0` and self-calibrate from the next activation onward.

**In-place `sigmas_cache` update on the SIMD path.** `sigmas_cache` is a flat `Vec<f64>`
indexed by kernel index. After the EMA update, `sigmas_cache[activated_kernel]` is
written directly. This avoids a full cache rebuild (`cache_valid = false`) on every
tick with `sigma_lr` enabled — one write vs O(N) copy.

**`#[serde(default)]` on both fields.** `rmp-serde` (used throughout the codebase)
rejects missing struct fields without this annotation. Any `KernelConfig` serialized
under 0.4.x would fail to deserialize without it.

## Alternatives considered

- **Per-kernel σ as a separate store** — adds indirection and a new data structure for
  what is already a field on `KernelUnit`. Rejected: `KernelUnit.sigma` is mutable and
  `set_sigma` already exists on `KernelStore`.
- **Update all kernels with score >= `theta_k`** — more aggressive adaptation but risks
  σ drift from weak activations. Rejected in favour of best-match only.
- **Separate `AdaptiveSigmaConfig` struct** — over-engineered for two fields. Rejected.
- **Always-on with `sigma_lr = 0.0` meaning disabled** — `0.0` is an invalid learning
  rate (EMA with α=0 is a no-op, not a disable). `Option` is semantically cleaner.

## Consequences

- `KernelConfig` gains `sigma_lr: Option<f64>` and `sigma_min: f64`, both with
  `#[serde(default)]`. No breaking change — defaults preserve existing behaviour.
- `KernelGraph::tick` gains a guarded EMA block after Step 5. Hot path cost when
  `sigma_lr = None`: one `Option` branch check per tick (zero-cost in practice).
- `docs/algorithm.md` gains §15. `docs/configuration.md` gains two rows and fixes
  the forward reference to Hoya §3.4.
- The SNLI experiment can be re-run with `sigma_lr: Some(0.1)` to measure the
  reduction in kernel count at D=512.
- `docs/theory.md` §2 capacity curve remains valid — it was measured with fixed σ
  and is now explicitly scoped to `sigma_lr = None`.
