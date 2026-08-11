# Decision: `ModalNetwork` in `sokm-multimodal`

**Version:** 0.4.0  
**Date:** 2026-08-03

## Decision

Add `ModalNetwork`, `ModalNetworkBuilder`, and `NetworkTickReport` to `sokm-multimodal`.
`ModalNetwork` is a synchronous N-modality cross-modal associative network with arbitrary directed
topology, implemented as `Vec<Box<dyn Modality>>` + `HashMap<(usize,usize), CrossEdgeStore>`.

## Context

`GestaltKernelGraph` hard-codes exactly two modalities. The Hoya HA-GRNN roadmap requires a
composition layer that can wire together arbitrary numbers of modalities — audio, visual, semantic,
proprioceptive — with directed cross-edge associations between any pair.

A new `sokm-network` crate was considered but rejected: the cross-edge primitives
(`CrossEdgeStore`, `CrossStore`, `cross_propagate_soft`, `cross_strengthen_deltas`) already live in
`sokm-multimodal`, and a new crate would create a layering dependency without adding any
encapsulation benefit. `ModalNetwork` coexists with `GestaltKernelGraph` in `sokm-multimodal` as
the N-modality generalisation of the same concept.

## Design choices

**Two-phase tick.** All modalities tick first; cross-strengthen/decay/prune runs after. This
prevents intra-tick order dependency: no modality's Hebbian update is influenced by cross-edge
propagation from another modality in the same timestep. `GestaltKernelGraph` used the same
discipline; `ModalNetwork` makes it explicit.

**Timestamp anchored to `src`.** Cross-edge strengthen and `prune_inactive` use
`inputs[src].event_time`. In the synchronous case all modalities share the same event time, so
this is a no-op distinction. In the async/agent case (Step 3) each modality ticks on its own
clock; the edge is driven by the src modality's clock, and dst's event time is intentionally not
used. This is documented in a comment at the strengthen call site. A future async extension may
revisit this if bidirectional temporal binding is required.

**No serde on `ModalNetwork`.** `Box<dyn Modality>` requires a type registry for
serialization — not provided at this layer. Callers serialize each modality independently and
reconstruct via `ModalNetworkBuilder::restore_cross`. This is the same pattern used by
`GestaltKernelGraph`.

**`recall_path` allows cycles.** Repeated modality indices (e.g. `[0, 1, 0]`) are permitted and
will loop back through the same edge. No guard is applied. This is documented in the method's doc
comment. Callers that need DAG semantics validate the path before calling.

**Topology query methods.** `has_connection(src, dst) -> bool` and
`connections() -> impl Iterator<Item=(usize,usize)>` are provided for two reasons:
`cross_edge_count` returning 0 is ambiguous (unregistered vs registered-but-untrained), and callers
reconstructing a network via `ModalNetworkBuilder` need to enumerate registered edges.

## Consequences

- `sokm-multimodal` now exports three new public types: `ModalNetwork`, `ModalNetworkBuilder`,
  `NetworkTickReport`.
- No new crate deps — `sokm` and `sokm-kernel` already in `Cargo.toml`.
- `GestaltKernelGraph` remains unchanged; both types coexist in `sokm-multimodal`.
- Step 3 of the roadmap (async binding, `ModalActivationState`, window W) depends on this type.

## `ModalNetworkBuilder::build()` returns `Result`

**Date:** 2026-08-11

`build()` → `Result<ModalNetwork, NetworkBuildError>` with `#[must_use]`.
`build_with_ontology()` likewise returns `Result<(ModalNetwork, NetworkOntology), NetworkBuildError>`.

`NetworkBuildError` variants:
- `InvalidModality { index: usize }` — `restore_cross` referenced a modality index never registered
- `DuplicateConnection { src: usize, dst: usize }` — `connect` called twice for the same pair

**Breaking:** callers must handle `Result`. Common case: `build().unwrap()` in tests, `build()?`
in error-propagating code.

The previous behavior was a panic on misconfiguration — incorrect for library code. Panics are
replaced by typed errors the caller can match on.

**Alternative rejected:** validate at each `add_modality`/`restore_cross` call — requires either
panicking eagerly or accumulating errors internally. Over-engineering for short-lived builders.
