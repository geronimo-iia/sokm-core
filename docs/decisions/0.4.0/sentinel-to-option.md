# Decision: sentinel values → Option<T>

**Date:** 2026-08-11
**Status:** Accepted

## Context

Three fields used sentinel values to represent "not set":

- `KernelConfig::p1_kernel: u64` — `u64::MAX` meant "never extinct"; any finite value was the
  inactivity threshold in ticks
- `KernelConfig::label_inherit_threshold: u32` — `u32::MAX` meant "never inherit"; any finite
  value was the co-activation count required before inheritance fires
- `CrossSokmConfig::p1: u64` — `u64::MAX` meant "disabled" for cross-edge inactivity pruning

The sentinel convention was undocumented at call sites, forced callers to know the magic values,
and complicated comparison logic (`if p1_kernel != u64::MAX`).

## Decision

Replace all three sentinels with `Option<T>`:

- `KernelConfig::p1_kernel: Option<u64>` — `None` = never extinct; `Some(n)` = extinct after n
  inactive ticks. `Some(0)` is validated as an error (instant extinction is meaningless).
- `KernelConfig::label_inherit_threshold: Option<u32>` — `None` = inheritance disabled; `Some(n)`
  = inherit after n co-activations.
- `CrossSokmConfig::p1: Option<u64>` — `None` = inactivity pruning disabled; `Some(n)` = prune
  after n inactive ticks.

Default values: all three default to `None` (disabled).

## Consequences

**Breaking:** existing code that set `p1_kernel: u64::MAX` or `p1: u64::MAX` must change to
`p1_kernel: None` / `p1: None`. Code that set finite values must wrap: `p1_kernel: Some(100)`.

**Positive:** intent is explicit at call sites. Validation in `KernelConfig::validate()` catches
`Some(0)` early with a typed `InvalidP1Kernel` error. No more magic sentinel comparisons in
`tick` and `prune` logic.

Serde representation changes: `null` for `None`, numeric for `Some(n)`. Serialized 0.3.x data
is incompatible (already broken by the `CrossEdgeStore` merge in 0.4.0).

## Alternatives rejected

**Keep sentinels, add `const` aliases:** e.g. `pub const P1_KERNEL_DISABLED: u64 = u64::MAX`.
Rejected — adds names but not type-level enforcement. `Option<u64>` is idiomatic Rust; the
compiler enforces exhaustive handling.
