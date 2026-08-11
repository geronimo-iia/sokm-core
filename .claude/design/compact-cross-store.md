# Design: CompactCrossStore + AnyCrossStore

**Date:** 2026-08-08
**Target:** 0.4.0
**Status:** Draft

## Problem

`CrossEdgeStore` uses `HashMap<(usize,usize), f64>` + `HashMap<(usize,usize), u64>` + `HashMap<usize, Vec<usize>>`.
hashbrown overhead: ~37B effective per edge at 8/7 load factor.

Iteration-heavy ops (`scale_all`, `prune_below`, `prune_inactive`) walk full HashMap slots.
At 10M+ edges: memory and cache pressure become prohibitive.
Merging `weights`+`ticks` into `edges: HashMap<(usize,usize),(f64,u64)>` was tried (commit `2b4296f`)
but regressed 16–28% at 1000+ kernels due to reduced cache density per slot (32B vs 24B).

## Solution

Two concrete implementations behind the existing `CrossStore` trait, selectable at runtime via `AnyCrossStore`.

### CompactCrossStore

```rust
use soa_rs::{Soa, Soars};

#[derive(Soars, Debug, Clone)]
#[soa_derive(Debug)]
struct CrossEdge {
    src:    u32,   // modal1 kernel index
    dst:    u32,   // modal2 kernel index
    weight: f32,   // edge weight in [0, w_max]
    tick:   u32,   // last-active tick (sentinel 0 = never touched)
}

pub struct CompactCrossStore {
    edges:   Soa<CrossEdge>,
    index:   HashMap<(u32, u32), u32>,   // (src,dst) → position in Soa
    reverse: HashMap<u32, Vec<u32>>,     // dst → [src list]
}
```

**Memory per edge:** 16B SoA data + ~30B index entry ≈ **46B effective**.
Worse than merged HashMap in raw bytes but `scale_all` and prune ops walk 4B/element
weight or tick slices — 8× cache density vs 32B tuple, SIMD auto-vectorizable.

**u32 limits:**

| Field | Max value | Limit |
|-------|-----------|-------|
| `src`, `dst` | `u32::MAX` = 4 294 967 295 | max ~4.3B kernel indices |
| `weight` | f32 range | sufficient for [0,1]; precision ~7 decimal digits |
| `tick` | `u32::MAX` = 4 294 967 295 | wraps at ~4.3B ticks |

Practical limits for 0.4.0 are well within these bounds. Upgrade path if needed:
- `src`/`dst`: change to `u64` when kernel count approaches 4B — mechanical, compile-guided
- `tick`: change to `u64` if tick rate × uptime > 4B (e.g. >4B ticks at 1M ticks/sec = ~71 min)
- `weight`: change to `f64` if weight precision matters (atypical for Hebbian weights in [0,1])

A type alias approach would simplify future migration:

```rust
// crates/sokm-multimodal/src/cross_compact.rs
type Idx = u32;   // change to u64 here only when needed
type Wgt = f32;   // change to f64 here only when needed
type Tck = u32;   // change to u64 here only when needed
```

### AnyCrossStore

```rust
pub enum AnyCrossStore {
    Hash(CrossEdgeStore),
    Compact(CompactCrossStore),
}

impl CrossStore for AnyCrossStore {
    fn get(&self, i: usize, j: usize) -> f64 {
        match self {
            Self::Hash(s) => s.get(i, j),
            Self::Compact(s) => s.get(i, j),
        }
    }
    // ... one match arm per method
}
```

Overhead: one branch per `CrossStore` method call. At 100M edges / tight loop: measurable
but dwarfed by the memory/cache savings. Acceptable trade-off.

**Conversion methods on `GestaltKernelGraph`:**

```rust
impl<...> GestaltKernelGraph<S1, S2, K1, K2> {
    /// Switch cross-edge storage to compact SoA representation.
    /// Recommended when edge count exceeds ~5M.
    pub fn switch_to_compact(&mut self) { ... }

    /// Switch back to HashMap representation.
    pub fn switch_to_hash(&mut self) { ... }
}
```

No new type parameter on `GestaltKernelGraph` — `cross` field type changes from
`CrossEdgeStore` to `AnyCrossStore`. `DefaultGestaltGraph` alias unchanged.

### Serde

```rust
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(tag = "repr")]
pub enum AnyCrossStore {
    #[serde(rename = "hash")]
    Hash(CrossEdgeStore),
    #[serde(rename = "compact")]
    Compact(CompactCrossStore),
}
```

Serialised form includes `"repr": "hash"` or `"repr": "compact"` tag.
Both variants serialise to/from their own format independently.
Serde-breaking change vs 0.3.x (acceptable — 0.4.0 already breaks serde).

## Files

| File | Change |
|------|--------|
| `Cargo.toml` (workspace) | add `soa-rs` path dep |
| `crates/sokm-multimodal/Cargo.toml` | add `soa-rs` dep |
| `crates/sokm-multimodal/src/cross.rs` | add `CrossEdge`, `CompactCrossStore`, `AnyCrossStore` |
| `crates/sokm-multimodal/src/graph.rs` | `cross: CrossEdgeStore` → `cross: AnyCrossStore`; add `switch_to_compact` / `switch_to_hash` |
| `crates/sokm-multimodal/src/lib.rs` | re-export `AnyCrossStore`, `CompactCrossStore` |
| `CHANGELOG.md` | note new `CompactCrossStore`, `AnyCrossStore`, conversion methods |

`CrossEdgeStore` and `CrossStore` trait are **unchanged** — no callers break.

## Memory comparison at scale

| Repr | 1M edges | 10M edges | 100M edges |
|------|----------|-----------|------------|
| 3-map HashMap (reverted) | ~60MB | ~600MB | ~6GB |
| merged 2-map HashMap (current) | ~37MB | ~370MB | ~3.7GB |
| CompactCrossStore (this) | ~46MB | ~460MB | ~4.6GB |

CompactCrossStore is not the most memory-dense option in raw totals (the index HashMap
dominates at large N). The real win is iteration bandwidth:

| Op | merged HashMap | CompactCrossStore |
|----|---------------|-------------------|
| `scale_all` | 32B/edge (weight+tick stride) | 4B/edge (weight slice only) |
| `prune_below` | 32B/edge | 4B/edge (weight slice) + 4B/edge (tick slice) |
| `prune_inactive` | 32B/edge | 4B/edge (tick slice only) |

## Open questions

1. Index rebuild after prune: `retain` on `Soa` then O(n) index rebuild. At 100M edges
   this is ~400M index insertions per prune cycle. May need amortized lazy rebuild.
2. `reindex` after compact: drain Soa, remap src/dst via maps, rebuild index + reverse.
   Same O(n) as current HashMap reindex.
3. soa-rs dependency: the local fork at `/Users/geronimo/dev/projects/libraries/rust/soa-rs`
   is not yet published. Will be published under a new name (TBD, likely `soars`) in a
   separate session. Until then, use a git dep for local development:
   `soa-rs = { git = "https://github.com/geronimo-iia/soa-rs" }`
   Before sokm 0.4.0 publishes to crates.io: swap to version dep once `soars` is live.

## Future

- If index HashMap still dominates memory at 100M+ edges: replace with a sorted
  `Vec<((u32,u32), u32)>` + binary search. Removes index overhead (~30B → 0B extra per edge),
  degrades random-access from O(1) to O(log n). Viable if `get`/`touch` are cold vs `scale_all`.
- If u32 limits become real: change `type Idx = u32` to `type Idx = u64` — compile-guided migration.
