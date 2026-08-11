# Decision: Send + Sync supertraits on Modality and GlobalEmotionPolicy

**Date:** 2026-08-11
**Status:** Accepted

## Context

`Modality` and `GlobalEmotionPolicy` are object-safe traits used in `Box<dyn Modality>` and
`Box<dyn GlobalEmotionPolicy>` contexts. Neither had `Send + Sync` supertraits.

Any caller that tried to share a `Box<dyn Modality>` across threads would get a compile error
with an unhelpful message ("the trait `Send` is not implemented for `dyn Modality`"). The fix
requires changing the trait definition — a breaking change that is easier to do once than to
repeat for every downstream user.

## Decision

Add `+ Send + Sync` supertraits to both traits:

```rust
pub trait Modality: Send + Sync { ... }
pub trait GlobalEmotionPolicy: Send + Sync { ... }
```

Add `static_assertions::assert_impl_all!` checks for four concrete types:
- `ConfiguredModality<HashEdgeStore<usize>, DefaultKernelStore>: Send + Sync`
- `EmotionalKernelGraph<HashEdgeStore<usize>, DefaultKernelStore, IdentityPolicy>: Send + Sync`
- `ConfiguredGestaltModality<...>: Send + Sync`
- `EmotionalConfiguredModality<...>: Send + Sync`

Four `impl` blocks required an explicit `where S: Send + Sync` bound to satisfy the compiler
where the generic edge-store type `S` was not already bounded.

## Consequences

**Breaking:** any `impl Modality for Foo` where `Foo` is not `Send + Sync` will fail to compile.
Acceptable — unsendable modalities are an edge case; the library's target use is multi-threaded
inference pipelines.

**Positive:** `Box<dyn Modality>` can be sent across thread boundaries. Downstream code that
wraps networks in `Arc<Mutex<...>>` no longer needs additional bounds.

The `static_assertions` crate added as a `dev-dependency` — compile-time only, zero binary cost.

## Alternatives rejected

**Leave unbounded, document instead:** rejected — documentation does not catch breakage at the
call site. A supertrait makes the requirement structural and compiler-checked.
