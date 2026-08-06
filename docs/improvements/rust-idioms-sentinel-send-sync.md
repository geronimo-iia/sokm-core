# Improvement: Rust Idioms — Sentinel Values and Send+Sync

**Status:** Proposed. No plan yet. Breaking API change for sentinel → Option.

## Problem 1: Sentinel values as disabled flags

`KernelConfig` uses `u64::MAX` and `u32::MAX` as sentinels meaning "disabled":

```rust
pub p1_kernel: u64,               // u64::MAX = disabled
pub label_inherit_threshold: u32, // u32::MAX = disabled
```

These are `Option<u64>` and `Option<u32>` in disguise. The sentinel pattern is
error-prone: a user setting `p1_kernel: 1_000_000` may not realize they are
close to the sentinel boundary. The disabled check `!= u64::MAX` is scattered
through the tick loop rather than being a type-level guarantee.

The same pattern exists in `SokmConfig::p1: u64` (though `SokmConfig` validates
`p1 > 0`, which partially mitigates it).

## Goal 1

Replace sentinel integers with `Option`:

```rust
pub p1_kernel: Option<u64>,               // None = disabled
pub label_inherit_threshold: Option<u32>, // None = disabled
```

All tick-loop checks become `if let Some(threshold) = kernel_cfg.p1_kernel { ... }`.
Default values become `None` (disabled by default, same as current behavior).

## Breaking change

All existing code that sets `p1_kernel: u64::MAX` or `label_inherit_threshold: u32::MAX`
must be updated to `None`. All code that reads these fields must handle `Option`.
Acceptable on the develop branch.

---

## Problem 2: No `Send + Sync` declarations

`KernelGraph<S, K>`, `GestaltKernelGraph`, `ModalNetwork`, and `EmotionalKernelGraph`
are `Send + Sync` when their type parameters are, but this is not declared or tested.
Multi-threaded agent runtimes wrapping these types in `Arc<Mutex<_>>` get no
compile-time safety guarantee — a non-`Send` type parameter would compile until
the `Arc` is moved across a thread boundary.

## Goal 2

Add `static_assertions` tests that verify `Send + Sync` for the concrete default
types:

```rust
#[cfg(test)]
mod send_sync {
    use static_assertions::assert_impl_all;
    use super::*;

    assert_impl_all!(DefaultKernelGraph<sokm::HashEdgeStore<usize>>: Send, Sync);
    assert_impl_all!(DefaultGestaltGraph: Send, Sync);
}
```

This catches regressions if a non-`Send` field is added without noticing.

## Scope

Problem 1: `crates/sokm-kernel/src/config.rs`, all call sites across the workspace.
Problem 2: `crates/sokm-kernel/src/graph.rs`, `crates/sokm-multimodal/src/graph.rs`,
`crates/sokm-multimodal/src/network.rs`. Requires adding `static_assertions` to
`[dev-dependencies]`.

## Notes

Problem 1 and Problem 2 are independent — they can be done in separate PRs.
Problem 2 is additive (tests only) and has no breaking changes.
