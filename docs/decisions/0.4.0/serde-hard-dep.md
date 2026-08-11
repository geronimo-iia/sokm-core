# Decision: serde as unconditional dependency

**Date:** 2026-08-11
**Status:** Accepted

## Context

All four crates (`sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`) had serde gated
behind a `serde` feature flag. This resulted in 43 `#[cfg_attr(feature = "serde", derive(...))]`
guards across 18 source files and two-function `#[cfg(feature = "serde")]` gates in
`serde_smoke.rs` integration tests.

`rmp-serde` was in `[dependencies]` (not dev-only) in several crates, unconditionally increasing
binary size even for users who did not want serialization.

The library's stated goal includes serializing trained networks for persistence and cross-process
exchange. Serde is not optional for that purpose.

## Decision

Make serde a hard (unconditional) dependency across all four crates:

- `serde` promoted from optional to `[dependencies]` with `features = ["derive"]` in every
  crate `Cargo.toml`
- `rmp-serde` moved to `[dev-dependencies]` in every crate (only used in roundtrip tests)
- All 43 `#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]` guards replaced
  with direct `#[derive(serde::Serialize, serde::Deserialize)]`
- `serde_smoke.rs` per-function `#[cfg(feature = "serde")]` gates removed
- The `serde` feature key removed from all `[features]` tables

## Consequences

**Breaking:** any downstream `Cargo.toml` that had `sokm = { ..., features = ["serde"] }` will
get an "unknown feature" error — must remove the feature key.

**Positive:** API surface is cleaner. No conditional compilation paths in production code.
Binary footprint increases by the serde derive macros (compile-time cost only; zero runtime cost
for types that are never serialized in a given binary).

`rmp-serde` no longer inflates release binaries.

## Alternatives rejected

**Keep feature-gated:** the main argument was "users who only want Hebbian mechanics should not
pay for serde". Rejected — serde macros are compile-time only; there is no runtime cost unless
a type is actually serialized. The ergonomic cost of 43 scattered guards outweighed the
theoretical benefit.
