# Decision: `newly_labelled` event surface

**Version:** 0.4.0  
**Date:** 2026-08-04

## Decision

Change `KernelTickReport::newly_labelled` from `usize` (count) to `Vec<(usize, u32)>`
(kernel-index + class pairs). Propagate through `ModalityReport` and `NetworkTickReport`
so the full event surface reaches `ModalNetwork::tick` callers.

## Context

Class inheritance fires inside `KernelGraph::tick`: when an unlabelled kernel co-activates
with a labelled neighbour above `label_inherit_threshold`, it inherits the neighbour's class.
Before this change, only the count of such events was returned — callers could not determine
which kernels were newly labelled or what class they inherited.

This meant:
- `sokm-store` could not update its `kernel_class` table after inheritance events.
- `sokm-mcp` could not surface `sokm_newly_labelled` events in `RememberResult`.
- The LLM taxonomy loop had no way to trigger "which kernels just self-organised into a class?"
  queries without a full re-scan of the kernel store.

## Why pairs, not a separate map

`Vec<(kernel_idx, class)>` is the minimal representation that answers both questions — which
kernel, what class — without requiring callers to cross-reference `kernel_class(i)` after the
tick. A separate `HashMap<usize, u32>` would be equivalent but heavier for typical event counts
(0–3 per tick in production workloads).

## Propagation through the stack

| Type | Field before | Field after |
|---|---|---|
| `KernelTickReport` | `newly_labelled: usize` | `newly_labelled: Vec<(usize, u32)>` |
| `ModalityReport` | absent | `newly_labelled: Vec<(usize, u32)>` |
| `NetworkTickReport` | absent | `newly_labelled: Vec<(usize, usize, u32)>` |

`NetworkTickReport` uses a triple `(modal_idx, kernel_idx, class)` to disambiguate — kernel
indices are per-modality and would collide without the modality discriminant.

## GestaltModality ambiguity (known, accepted)

`ConfiguredGestaltModality` wraps two sub-modalities. Its `newly_labelled` field concatenates
both sub-modality vecs, with modal2 kernel indices offset by `modal1.kernel_count()`. This
means kernel indices in the output are unique within the gestalt modality's combined kernel
space, but the sub-modality of origin is not recoverable from the field alone. Consumers that
need exact sub-kernel identity must use `ModalNetwork` with two separate nodes.

## `#[non_exhaustive]` on `ModalityReport`

Adding a field to a non-`non_exhaustive` struct is a semver break — downstream code using
struct update syntax or exhaustive matches would fail to compile. `#[non_exhaustive]` was added
to `ModalityReport` in the same commit as the new field, so the two breaking changes are
contained in a single version boundary. This required a `ModalityReport::new(...)` constructor
because `#[non_exhaustive]` forbids external struct literal construction.
