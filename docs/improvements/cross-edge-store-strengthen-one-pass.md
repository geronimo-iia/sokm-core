# Improvement: CrossEdgeStore::strengthen One-Pass Optimization

**Status:** Proposed. `cross-edge-store-merge` prerequisite already landed (2026-08-11).

## Problem

`CrossStore::strengthen` is a default trait method:

```rust
fn strengthen(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig, tick: u64) {
    self.apply_increments(deltas, cfg);
    for &(i, j, _) in deltas {
        self.touch(i, j, tick);
    }
}
```

The merge (`cross-edge-store-merge`) unified `weights` + `ticks` into `edges: HashMap<(i,j),(f64,u64)>`. That landed. The remaining gap: `strengthen` default impl still makes **two passes over `deltas`**:
1. `apply_increments` — `edges.get_mut` or `edges.insert` per delta
2. second loop in `strengthen` — `touch` = another `edges.get_mut` per delta

Same key, two lookups. A concrete `CrossEdgeStore` override folds both into one:

```rust
impl CrossEdgeStore {
    fn strengthen_impl(&mut self, deltas: &[(usize, usize, f64)], cfg: &CrossSokmConfig, tick: u64) {
        for &(i, j, delta) in deltas {
            if let Some(e) = self.edges.get_mut(&(i, j)) {
                e.0 = (e.0 + delta).min(cfg.w_max);
                e.1 = tick;
            } else {
                self.edges.insert((i, j), (cfg.w_init, tick));
                self.reverse.entry(j).or_default().push(i);
            }
        }
    }
}
```

Then override `strengthen` in the `CrossStore` impl to call this.

## Scope

`crates/sokm-multimodal/src/cross.rs` only. No trait change — override on `CrossEdgeStore` impl.

## Condition

Only worth doing if `strengthen` shows as hot in a profile or the benchmark shows a measurable difference post-merge. At low edge counts (< 10k) the difference will be noise. Check the `gestalt_tick` bench after the merge lands.

## Notes

This was not included in the `cross-edge-store-merge` plan because it is not a correctness fix and the gain is conditional on profile evidence. The merge plan captures the certain win (structural reduction); this captures the conditional follow-on.
