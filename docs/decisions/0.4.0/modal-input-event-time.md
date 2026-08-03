# Decision: rename `ModalInput.tick` → `event_time`, add `ModalityReport.event_time`

**Version:** 0.4.0  
**Date:** 2026-08-03

## Decision

Rename `ModalInput.tick: u64` to `ModalInput.event_time: u64`.  
Add `event_time: u64` to `ModalityReport` — echoed from the input.

## Context

`ModalInput.tick` was serving two roles simultaneously:

1. Internal Hebbian counter — passed to `KernelGraph::tick` for decay, prune, and `last_active` bookkeeping.
2. Temporal coordinate for cross-modal binding — needs to be comparable across modalities in a multi-modality network.

In the synchronous case these are the same value. In the async/agent case they diverge: each modality maintains its own internal Hebbian clock, but the temporal coordinate for binding must be a shared event time comparable across modalities.

The name `tick` implies an internal counter. It does not communicate "this is when this event happened relative to other modalities." A `ModalNetwork` implementation (Step 2 in the roadmap) needs to compare activation times across modalities to determine co-occurrence; using `tick` for that purpose is ambiguous and error-prone.

`ModalityReport` previously had no timestamp. The composition layer had to correlate input and output externally — fragile when modalities tick independently. Adding `event_time` to the report makes each record self-contained: the composition layer receives what activated *and* when.

## Consequences

- **Breaking:** `ModalInput { tick: ... }` call sites must rename the field to `event_time`.
- All four `Modality` impls (`ConfiguredModality`, `EmotionalKernelGraph`, `EmotionalConfiguredModality`, `ConfiguredGestaltModality`) echo `input.event_time` into their `ModalityReport`.
- No change to the `Modality` trait method signatures.
- No semantic change — the value threaded through is identical; only the name and the echoed field are new.
- Prepares `ModalNetwork::tick` (Step 2) to build `ModalActivationState` directly from `ModalityReport` without external bookkeeping.

## Alternatives rejected

**Keep `tick`, add a separate `timestamp` field to `ModalInput`:** Two fields, one value in the synchronous case. Redundant and confusing. The single field just needs a better name.

**Add `event_time` to `ModalityReport` only, keep `tick`:** Inconsistent naming between input and output. The report would echo a field called `tick` as `event_time` — wrong.
