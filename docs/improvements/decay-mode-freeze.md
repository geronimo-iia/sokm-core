# Improvement: DecayMode::Freeze — inference-time read-only tick

**Status:** Proposed. Decision doc: `docs/decisions/0.4.0/decay-mode-freeze.md`.

## Problem

There is no way to run a full `KernelGraph::tick` cycle — scores, STM update,
extinction, label inheritance, `KernelTickReport` — without mutating edge state.

`DecayMode::Skip` suppresses decay but strengthen and prune still run. It is
only safe for inference when `activated` is empty, and that contract is implicit
— nothing enforces it.

## Change

One new variant in `sokm/src/ops.rs`:

```rust
pub enum DecayMode {
    Apply,
    Skip,
    Freeze,  // new
}
```

One new match arm in `sokm::tick`:

```rust
DecayMode::Freeze => {
    return SokmReport {
        edges_alive: store.edge_count(),
        strengthened: 0,
        pruned: 0,
    };
}
```

No other production code changes. `KernelGraph`, `GestaltKernelGraph`,
`EmotionalKernelGraph`, and `ModalNetwork` all delegate edge mutation to
`sokm::tick` — they are unaffected.

## Scope

| File | Change |
|------|--------|
| `crates/sokm/src/ops.rs` | Add `Freeze` variant, one match arm in `tick()` |
| `crates/sokm/src/ops.rs` (tests) | Add two tests: `Freeze` leaves weights unchanged, `Freeze` report has `strengthened=0` and `pruned=0` |

No changes to `sokm-kernel`, `sokm-emotion`, or `sokm-multimodal`.

## Tests to add

```rust
#[test]
fn tick_freeze_leaves_weights_unchanged() {
    let mut s: HashEdgeStore<u32> = HashEdgeStore::new();
    s.set_weight(0, 1, 0.5);
    s.touch(0, 1, 1);
    let cfg = SokmConfig::default();
    // Freeze with live activations — strengthen must not run
    tick(&mut s, &[(0, 1.0), (1, 1.0)], 2, &cfg, DecayMode::Freeze);
    assert!((s.get_weight(0, 1) - 0.5).abs() < 1e-10);
}

#[test]
fn tick_freeze_report_has_zero_strengthened_and_pruned() {
    let mut s: HashEdgeStore<u32> = HashEdgeStore::new();
    s.set_weight(0, 1, 0.5);
    let cfg = SokmConfig::default();
    let report = tick(&mut s, &[(0, 1.0), (1, 1.0)], 1, &cfg, DecayMode::Freeze);
    assert_eq!(report.strengthened, 0);
    assert_eq!(report.pruned, 0);
    assert_eq!(report.edges_alive, 1);
}
```

## Notes

- `DecayMode` is `#[non_exhaustive]` — check before adding the variant. If it
  is not, adding `Freeze` is a breaking change for downstream match arms. Add
  `#[non_exhaustive]` at the same time if not already present, or accept the
  break in the 0.4.0 window.
- `KernelGraph::tick` comment at the label inheritance block says "Runs
  regardless of DecayMode — DecayMode::Skip suppresses Hebbian edge updates".
  Update that comment to mention `Freeze` as well.
