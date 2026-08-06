# Improvement: ModalNetwork Timestamp Monotonicity

**Status:** Proposed. No plan yet.

## Problem

`ModalNetwork::tick` uses `inputs[src].event_time` as the timestamp for cross-edge
strengthen and inactivity pruning:

```rust
let t = inputs[src].event_time;
cross.strengthen(&deltas, &self.cross_cfg, t);
cross.scale_all(decay_factor);
let pruned_i = cross.prune_inactive(t, self.cross_cfg.p1);
```

No monotonicity requirement is enforced or documented. If a caller passes
`event_time` values that go backward (e.g. replaying events, clock skew in a
distributed system, or a bug in the caller), `prune_inactive` computes
`current_tick.saturating_sub(last_active)` — with backward time, this
`saturating_sub` returns 0, meaning no edges are pruned even if they should be.
Edges that should have expired survive indefinitely.

Additionally, when two modalities have different `event_time` values in the same
tick, cross edges driven by `src` use `src`'s clock. The `dst` modality's
`event_time` is ignored for pruning purposes. This is documented in `network.rs`
but has no enforcement.

## Goal

1. Add a `debug_assert!` in `ModalNetwork::tick` that checks `event_time` is
   non-decreasing relative to the last seen tick per modality:

```rust
debug_assert!(
    input.event_time >= self.last_event_time[i],
    "event_time must be non-decreasing: modality {i} got {} after {}",
    input.event_time, self.last_event_time[i]
);
```

This requires adding `last_event_time: Vec<u64>` to `ModalNetwork`, initialized
to 0 and updated each tick.

2. Document the src-clock anchoring behavior in `ModalNetwork::tick`'s rustdoc
   (currently only in a code comment).

## Scope

`crates/sokm-multimodal/src/network.rs` — `ModalNetwork` struct and `tick` method.

## Notes

The `debug_assert!` catches bugs in debug builds without runtime cost in release.
It does not prevent the behavior — it makes it visible. A hard error would be
too strict for use cases where event times are legitimately non-monotonic (e.g.
out-of-order event processing). The assert is the right level of enforcement for
a library.

`last_event_time` is transient state — it should not be serialized. Mark with
`#[cfg_attr(feature = "serde", serde(skip))]` and initialize to 0 on
deserialization.
