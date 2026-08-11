# Decision: DecayMode::Freeze — read-only tick variant

**Date:** 2026-08-11
**Status:** Proposed

## Context

`DecayMode` currently has two variants:

```rust
pub enum DecayMode {
    Apply,  // decay + strengthen + prune
    Skip,   // strengthen + prune (no decay)
}
```

`Skip` was designed for bulk import and replay — loading a serialised graph
where the edge weights are already correct and should not be attenuated by a
decay pass. It works correctly for that use case when `activated` is empty
(strengthen is a no-op, only decay is suppressed).

The gap: there is no way to run a full tick cycle — compute scores, update STM,
fire label inheritance, record extinction — without mutating any edge state.
Callers who want inference-time activation (scores + STM + report) without
modifying the trained graph have no clean path. The workarounds are:

- Use `score()` / `propagate_soft()` directly — pure, but no STM update, no
  extinction, no label inheritance, no `KernelTickReport`.
- Use `DecayMode::Skip` with empty `activated` — suppresses decay but not
  strengthen/prune; fragile if the caller accidentally passes live activations.
- Clone the graph before each inference tick — correct but expensive.

## Decision

Add `DecayMode::Freeze` as a third variant:

```rust
pub enum DecayMode {
    Apply,   // decay + strengthen + prune  — normal training
    Skip,    // strengthen + prune          — bulk import / replay
    Freeze,  // (none)                      — inference / read-only
}
```

In `sokm::tick`, `Freeze` returns immediately after counting edges — no decay,
no strengthen, no prune:

```rust
DecayMode::Freeze => {
    return SokmReport {
        edges_alive: store.edge_count(),
        strengthened: 0,
        pruned: 0,
    };
}
```

`KernelGraph::tick` requires no changes — it delegates edge mutation to
`sokm::tick`. Growth, STM update, extinction check, and label inheritance all
run regardless of `DecayMode`, which is correct: inference still needs the
activated kernel index, STM blend output, and newly-labelled events.

## Semantics of each variant

| Variant  | decay | strengthen | prune | Use case |
|----------|-------|------------|-------|----------|
| `Apply`  | ✓     | ✓          | ✓     | Normal training tick |
| `Skip`   | ✗     | ✓          | ✓     | Bulk import, replay — empty `activated` assumed |
| `Freeze` | ✗     | ✗          | ✗     | Inference — full report, no edge mutation |

## Alternatives Rejected

**`score()` / `propagate_soft()` for inference** — pure but incomplete. No STM
update means the STM blend output (`stm_output()`) drifts from what a real tick
would produce. No extinction means the kernel set diverges from what training
would have produced. Callers end up reimplementing tick logic piecemeal.

**Clone before inference tick** — correct but O(B) allocation per inference
call. Unacceptable on hot paths.

**`DecayMode::Skip` with empty `activated`** — works today but is fragile: the
contract is implicit (caller must pass empty `activated`), not enforced. A
caller passing live activations silently strengthens edges.

## Consequences

- `DecayMode` gains a third variant — non-exhaustive match arms in downstream
  code will get a compile error. This is intentional: callers must decide
  explicitly how to handle `Freeze`.
- `sokm::tick` gains one match arm — trivial change.
- No changes to `KernelGraph`, `GestaltKernelGraph`, `EmotionalKernelGraph`,
  or `ModalNetwork` — they all delegate to `sokm::tick`.
- `SokmReport::strengthened` and `SokmReport::pruned` are `0` on `Freeze`
  ticks — callers that inspect these fields for training diagnostics should
  not use `Freeze` during training.
