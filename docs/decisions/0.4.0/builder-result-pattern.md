# Decision: ModalNetworkBuilder::build() returns Result

**Date:** 2026-08-11
**Status:** Accepted

## Context

`ModalNetworkBuilder::build()` previously returned `ModalNetwork` directly — it panicked on
misconfiguration (e.g. a `restore_cross` referencing an out-of-bounds modality index). Panics
in library code are incorrect; the caller should receive an error it can handle.

## Decision

`build()` → `Result<ModalNetwork, NetworkBuildError>` with `#[must_use]`.

`NetworkBuildError` is a non-exhaustive typed enum:
- `InvalidModality { index: usize }` — a cross-edge restore referenced a modality index that
  was never registered
- `DuplicateConnection { src: usize, dst: usize }` — `connect` called twice for the same pair

`build_with_ontology()` likewise returns `Result<(ModalNetwork, NetworkOntology), NetworkBuildError>`.

## Consequences

**Breaking:** callers of `build()` must handle `Result`. The common case is `build().unwrap()`
in tests or `build()?` in error-propagating code.

**Positive:** misconfigured builders surface a typed error instead of a panic at runtime.
`#[must_use]` ensures callers do not silently discard the `Result`.

## Alternatives rejected

**Validate at each `add_modality` / `restore_cross` call:** would require either panicking
eagerly or storing errors internally. Storing errors internally (builder accumulates errors,
`build()` reports them all) was considered but rejected as over-engineering for the current
use cases — builders are typically short-lived and constructed immediately before `build()`.
