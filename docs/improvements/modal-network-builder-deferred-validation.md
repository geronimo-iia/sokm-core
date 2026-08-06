# Improvement: ModalNetworkBuilder Deferred Validation

**Status:** Proposed. No plan yet. Breaking API change — target develop branch.

## Problem

`ModalNetworkBuilder::restore_cross` currently panics immediately if `src` or
`dst` is out of bounds:

```rust
pub fn restore_cross(mut self, src: usize, dst: usize, store: CrossEdgeStore) -> Self {
    assert!(src < self.network.modalities.len(), "src modality index out of bounds");
    assert!(dst < self.network.modalities.len(), "dst modality index out of bounds");
    self.network.cross.insert((src, dst), store);
    self
}
```

Panicking during builder chaining is poor ergonomics. The caller cannot recover —
a panic unwinds the entire chain. In deserialization contexts (the primary use
case for `ModalNetworkBuilder`), a panic is unacceptable; the caller needs a
`Result` to handle corrupt or mismatched snapshots gracefully.

## Goal

Move all validation to `build()`, which returns `Result<ModalNetwork, NetworkBuildError>`:

```rust
pub fn build(self) -> Result<ModalNetwork, NetworkBuildError>
```

`restore_cross` stores the pending edge without validating indices. `build()`
validates all registered cross edges against the final modality count before
returning the network.

```rust
#[derive(Debug)]
pub enum NetworkBuildError {
    CrossEdgeSrcOutOfBounds { src: usize, modality_count: usize },
    CrossEdgeDstOutOfBounds { dst: usize, modality_count: usize },
}
```

## Scope

`crates/sokm-multimodal/src/network.rs` — `ModalNetworkBuilder` only.

All call sites of `build()` must be updated to handle `Result`. Current call
sites: tests in `network.rs`, example `modal_network.rs`.

## Breaking change

`build(self) -> ModalNetwork` becomes `build(self) -> Result<ModalNetwork, NetworkBuildError>`.
All existing callers must add `.unwrap()` or proper error handling.

Acceptable on the develop branch before any stable release.

## Notes

`with_descriptor` panics if called before `add_modality` — this is a programming
error (wrong call order), not a data error. That panic is appropriate and stays.
Only data-dependent validation (index bounds) moves to `build()`.
