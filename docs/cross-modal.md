# Cross-Modal Reference

Concepts, calibration, and patterns for cross-modal associative memory in
`sokm-multimodal`.

## What a cross edge is

A cross edge `(i, j)` connects kernel `i` in one modality to kernel `j` in another.
It has a single scalar weight `w ∈ (0, w_max]`. Edges are directed and stored in a
`CrossEdgeStore` keyed by `(usize, usize)`.

Cross edges are Hebbian: they form and strengthen when two modalities co-activate
kernels of the same class label in the same temporal window. They decay every tick
and are pruned when weight falls below `min_weight` or the edge has been inactive
for more than `p1` ticks.

Semantics: a strong cross edge from kernel `i` (modality A) to kernel `j` (modality B)
means "when A sees the pattern associated with kernel `i`, it predicts that B will
activate kernel `j`". Direction encodes predictive asymmetry — register both directions
(`connect(a,b)` + `connect(b,a)`) for bidirectional association.

## Two implementations

| Type | Modalities | Topology |
|------|-----------|----------|
| `GestaltKernelGraph` | exactly 2, hard-coded | bidirectional implicit |
| `ModalNetwork` | N, arbitrary | explicit directed via `connect(src,dst)` |

Both use the same `CrossEdgeStore`, `CrossSokmConfig`, and free-function primitives
(`cross_propagate_soft`, `cross_strengthen_deltas`). `GestaltKernelGraph` is the
performance-optimised concrete type; `ModalNetwork` generalises it.

## Two-phase tick

Both implementations use a two-phase tick:

1. **All modalities tick.** Each modality runs its own Hebbian learning step
   independently. No cross-modal influence during this phase.
2. **All cross edges strengthen / decay / prune.** Uses the activation reports from
   phase 1.

This ordering prevents intra-tick order dependency: modality A's learning is not
influenced by cross-propagation from modality B in the same timestep. If phase 1
and phase 2 were interleaved, the first modality to tick would receive stale cross
signals while the last would receive fresh ones — a source of subtle, load-order
bugs.

## Cross-modal Hebbian strengthen

Strengthen fires when both modalities have `activated` kernels with matching class
labels. The delta is:

```
w(i,j) = w_init          if edge (i,j) is new
w(i,j) += δ              if edge (i,j) exists, clamped to w_max
```

`require_class_match = true` (default): only same-class pairs strengthen.
`None`-labelled kernels never participate in cross-modal strengthen.

`require_class_match = false`: any co-activated pair strengthens, regardless of
label. Use for unsupervised binding where class labels are not available.

## Decay and prune

Every tick, all edges decay:

```
w *= exp(-ξ)
```

Two prune passes follow decay:

1. **Weight floor**: remove edges where `w < min_weight`.
2. **Inactivity extinction**: remove edges where `current_tick - last_active > p1`.
   Strict `>` — an edge touched at tick T survives for exactly `p1` inactive ticks
   and is pruned at tick `T + p1 + 1`.

`p1 = u64::MAX` disables inactivity extinction (default). Set a finite `p1` when
memory footprint must be bounded in long-running systems.

## Recall

**Single-hop recall** (`recall(src, x, dst)` on `ModalNetwork`,
`recall_from_modal1`/`recall_from_modal2` on `GestaltKernelGraph`):

```
dst_score[j] = Σ_i  γ · w(i,j) · src_score[i]
```

All kernels with `src_score[i] > 0` contribute proportional to score. `γ` attenuates
the signal across the edge boundary.

**Multi-hop recall** (`recall_path(x, &[a, b, c])` on `ModalNetwork`):

Applies single-hop recall repeatedly along the path. Signal attenuates by `γ` at
each hop. A path of length N attenuates the original score by `γ^(N-1)`.

Both `recall` and `recall_path` are pure — no state change.

Cyclic paths (`[0, 1, 0]`) are permitted and traverse the edges in order. No guard
is applied — callers that require DAG semantics must validate the path.

## `CrossSokmConfig` parameters

| Field | Default | Effect |
|-------|---------|--------|
| `gamma` | 0.9 | Propagation attenuation per hop. Lower = faster signal decay across edges. |
| `delta` | 0.05 | Hebbian increment per co-activation. Higher = faster edge formation, overshoots easily. |
| `w_init` | 0.1 | Initial weight on first co-activation. Should be above `min_weight`. |
| `w_max` | 1.0 | Weight ceiling. Keep at 1.0 unless recall scores need rescaling. |
| `min_weight` | 0.001 | Prune floor. Lower = more edges survive long decay periods. |
| `xi` | 0.01 | Decay constant. `exp(-0.01)` ≈ 0.99 per tick — slow decay. Increase for faster forgetting. |
| `p1` | u64::MAX | Inactivity extinction period. Disabled by default. |
| `require_class_match` | true | Restricts Hebbian strengthen to same-class pairs. |

### Calibration guidance

**Edge lifetime under no reinforcement:**

An edge at weight `w_init` decays to `min_weight` after approximately
`log(w_init / min_weight) / xi` ticks.
With defaults: `log(0.1 / 0.001) / 0.01` = ~460 ticks.
This matches the saturation observed in benchmarks (see `docs/benchmarks.md`).

To shorten: increase `xi` or `min_weight`. To extend: decrease `xi`.

**Edge formation speed:**

An edge reaches `w_max` from `w_init` after approximately
`(w_max - w_init) / delta` co-activations.
With defaults: `(1.0 - 0.1) / 0.05` = 18 co-activations.

To form edges faster: increase `delta` or lower `w_init`. To slow down: decrease `delta`.

**Recall signal strength after N hops:**

The signal arriving at the end of an N-hop path is attenuated by `γ^(N-1)`.
With `gamma = 0.9`: 1 hop → 0.9, 2 hops → 0.81, 5 hops → 0.59.
Paths longer than ~7 hops produce recall scores below 0.5 at default `gamma`.

## timestamp semantics in `ModalNetwork`

Cross-edge `strengthen` and `prune_inactive` use `inputs[src].event_time` as the
clock for edge `(src, dst)`. The dst modality's `event_time` is not used.

In the synchronous case all modalities share the same `event_time`, so this is a
no-op distinction. In the async case (Step 3), modalities tick on independent clocks
and the src clock drives the cross edge. Staleness is judged from the src perspective:
a dst modality that has recently activated will not prevent an edge from being pruned
if the src has been inactive.

## compact() and cross-edge reindexing

After `compact(idx)` on a `ModalNetwork`, all cross edges referencing modality `idx`
(on either the src or dst side) are reindexed using the compaction map. Edges
referencing extinct kernels are dropped automatically.

Call `compact` between ticks only. The correct sequence for a training-then-compact
lifecycle:

```rust
// Training phase — tick repeatedly
for t in 0..N {
    net.tick(&xs, &inputs);
}

// Compact phase — between ticks, per modality
for idx in 0..net.modality_count() {
    net.compact(idx);
}

// Resume training
```

See invariants #2 and #11 in `docs/invariants.md`.

## maintain() and cross-edge reindexing

`ModalNetwork::maintain()` is the higher-level alternative to calling `compact()` per
modality. It runs the full maintenance pass (compact → merge_similar → compact) on
every modality, then reindexes all cross edges using the composed index maps.

```rust
// After a training phase — one call handles all modalities and cross edges.
net.maintain();
```

Differences from `compact(idx)`:
- Covers all modalities in one call (no loop needed).
- Also consolidates near-duplicate kernels via `merge_similar` when `KernelConfig::merge_similar` is set.
- Cross edges referencing merged kernels are transferred to the surviving kernel and reindexed.

After `maintain()` returns, all cross-edge kernel indices are valid for the new layout.
See invariants #13–15 in `docs/invariants.md` and `docs/composition.md` for the lifecycle pattern.

## `ClassAlignment` — directed class equivalence table

### The problem

`require_class_match` fires on raw `u32` equality. Two independently-labelled modalities can
assign different integers to the same concept: `audio:1=dog`, `semantic:7=dog`. With raw
equality, no cross edge ever forms between them even though they describe the same thing.

### The solution

`ClassAlignment` is a `HashSet<ClassAlignmentKey>` where each key records a directed
equivalence:

```rust
pub struct ClassAlignmentKey {
    pub src_modal: usize,
    pub src_class: u32,
    pub dst_modal: usize,
    pub dst_class: u32,
}
```

When a `ClassAlignment` is attached to a `ModalNetwork` via `set_alignment()`, the
`cross_strengthen_deltas` function (now 6-arg: `modal1, modal2, cfg, src, dst, alignment`)
consults it: a pair `(src_modal, src_class)` → `(dst_modal, dst_class)` is treated as a
class match for the purpose of Hebbian strengthen, even if the raw integers differ.

### Declaring equivalences

```rust
use sokm::{ClassAlignment, ClassAlignmentKey};

let mut alignment = ClassAlignment::default();

// audio:1 (dog) is equivalent to semantic:7 (dog) — directed: audio → semantic
alignment.insert(ClassAlignmentKey { src_modal: 0, src_class: 1, dst_modal: 1, dst_class: 7 });

// For symmetric binding, declare both directions
alignment.insert(ClassAlignmentKey { src_modal: 1, src_class: 7, dst_modal: 0, dst_class: 1 });

net.set_alignment(Some(alignment));
```

Direction matters: a key `(src_modal=0, src_class=1, dst_modal=1, dst_class=7)` only applies
when strengthening the edge from modality 0 → modality 1. For the reverse direction (1 → 0),
declare a separate key. This lets you model asymmetric concept relationships.

### Interaction with `require_class_match`

When `require_class_match=false`, the alignment table is ignored — all co-activations strengthen.

When `require_class_match=true` (default) and an alignment is attached:
1. First, raw `u32` equality is checked (fast path).
2. If that fails, the alignment table is consulted.
3. A match in either step triggers strengthen.

When no alignment is attached, behaviour is identical to before: raw equality only.

`ClassAlignment` is serialisable independently (same pattern as `NetworkOntology` — store it
separately and attach at load time).

See `docs/decisions/0.4.0/class-alignment.md` for the design rationale.

## Serialization pattern

`CrossEdgeStore` is serializable (with `serde` feature). The topology is not stored
inside the network — enumerate it before serializing:

```rust
// Capture topology
let topology: Vec<(usize, usize)> = net.connections().collect();

// Serialize each CrossEdgeStore
let stores: Vec<_> = topology.iter()
    .map(|&(src, dst)| {
        // get the store — requires a custom accessor or snapshot approach
        (src, dst, /* serialized store */)
    })
    .collect();
```

On reconstruction, use `ModalNetworkBuilder::restore_cross` to restore each store.
The modality order must match the original registration order (same indices).

See `docs/composition.md` for the full reconstruction pattern.
