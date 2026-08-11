# Decision: KernelGraph API and correctness

**Date:** 2026-08-06 / 2026-08-11
**Status:** Accepted

## 1. KernelTickParams — parameter grouping

### Decision

Introduce `KernelTickParams<'a>` grouping the four constant-per-loop parameters. `class` stays
as a direct argument — it is per-activation input, not a tick-level config parameter.

```rust
pub struct KernelTickParams<'a> {
    pub current_tick: u64,
    pub sokm_cfg: &'a SokmConfig,
    pub kernel_cfg: &'a KernelConfig,
    pub decay: DecayMode,
}

pub fn tick(&mut self, x: &[f64], class: Option<u32>, params: &KernelTickParams<'_>) -> KernelTickReport
```

All call sites migrated in a single compiler-guided pass. No `tick_with` additive variant.

### Context

`KernelGraph::tick` had 6 non-`self` parameters. `sokm_cfg` and `kernel_cfg` are both `&Config`
references, positionally adjacent — a caller swapping them compiles silently and produces wrong
behavior. The four constant parameters were always passed together, never a subset.

`GestaltKernelGraph::tick` built one `KernelTickParams` and passes the same reference to both
`modal1.tick` and `modal2.tick` — impossible to diverge configs between the two modalities
by accident.

**Alternative rejected:** `tick_with` additive variant — leaves two signatures forever; tests
keep using the old form; dead weight indefinitely.

## 2. Sentinel values → Option<T>

### Decision

Replace three sentinel-valued fields with `Option<T>`:

- `KernelConfig::p1_kernel: u64` (sentinel `u64::MAX`) → `Option<u64>` (`None` = disabled)
- `KernelConfig::label_inherit_threshold: u32` (sentinel `u32::MAX`) → `Option<u32>` (`None` = disabled)
- `CrossSokmConfig::p1: u64` (sentinel `u64::MAX`) → `Option<u64>` (`None` = disabled)

All three default to `None`. `KernelConfig::validate()` rejects `Some(0)` for `p1_kernel`
with a typed `InvalidP1Kernel` error.

**Breaking:** `p1_kernel: u64::MAX` → `p1_kernel: None`; finite values must wrap: `p1_kernel: Some(100)`.

**Alternative rejected:** `const` aliases — adds names but not type-level enforcement; `Option<T>`
is idiomatic Rust and compiler-enforced.

## 3. touch() high-water mark

### Decision

`DefaultKernelStore::touch` uses high-water mark semantics: `last_activated` only advances
forward. Non-monotonic ticks are silently ignored.

```rust
// one-line fix:
if tick > self.kernels[i].last_activated { self.kernels[i].last_activated = tick; }
```

Two tests pin the invariant: `touch_does_not_decrease_last_activated` (unit) and
`backward_time_does_not_extinguish_live_kernel` (integration — tick 10 → 5 → 11, kernel
survives with `p1_kernel = Some(5)`).

### Context

When called with a backward tick, `last_activated` would decrease. `prune_inactive` computes
`current_tick - last_activated > p1_kernel` — a decreased `last_activated` triggers spurious
extinction on the next forward tick.

**Alternative rejected:** reject backward ticks with an error — would require changing the
`KernelStore` trait signature. Silent ignore is correct for an internal bookkeeping update.

## 4. DecayMode::Freeze — read-only tick

### Decision

Add `DecayMode::Freeze` as a third variant. In `sokm::tick`, `Freeze` returns immediately
after counting edges — no decay, no strengthen, no prune:

```rust
DecayMode::Freeze => return SokmReport { edges_alive: store.edge_count(), strengthened: 0, pruned: 0 }
```

`KernelGraph::tick` unchanged — growth, STM update, extinction check, and label inheritance all
run regardless of `DecayMode`. Inference still gets activated kernel index, STM blend output,
and newly-labelled events.

| Variant  | decay | strengthen | prune | Use case |
|----------|-------|------------|-------|----------|
| `Apply`  | ✓     | ✓          | ✓     | Normal training |
| `Skip`   | ✗     | ✓          | ✓     | Bulk import / replay |
| `Freeze` | ✗     | ✗          | ✗     | Inference — full report, no edge mutation |

**Breaking:** downstream exhaustive matches on `DecayMode` must add a `Freeze` arm.

### Context

`Skip` was designed for bulk import where `activated` is empty. It is fragile for inference —
if the caller accidentally passes live activations, edges are silently strengthened.
`Freeze` makes the read-only contract explicit and enforced.

**Alternatives rejected:**
- `score()` / `propagate_soft()` for inference — no STM update, no extinction, no `KernelTickReport`.
- Clone before inference tick — O(B) allocation per call, unacceptable on hot paths.
- `DecayMode::Skip` with empty `activated` — fragile implicit contract.
