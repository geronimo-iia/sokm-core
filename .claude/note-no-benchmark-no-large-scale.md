# Known Limitation: No large-scale validation, isolated op benches missing

## Current bench coverage (as of 0.4.0 window)

`crates/sokm-multimodal/benches/gestalt.rs` exists with:
- `gestalt_tick` — HashEdgeStore, (n,d) ∈ {100×16, 500×16, 1000×16, 500×358, 1000×358}
- `gestalt_tick_sparse` — SparseEdgeStore, same pairs
- `gestalt_tick_no_class_match` — require_class_match=false, same pairs
- `compact_reindex` — isolated CrossEdgeStore reindex at n=1000, extinction 0/25/50/75%
- `recall_from`, `recall_from_modal2` — same (n,d) pairs

## Gaps

**Scale:**
- Max 1000 kernels per modality — need 10k, 100k
- `make_graph` trains each kernel exactly once → ~n cross edges (sparse). Need a dense
  training scenario (repeated ticks, `require_class_match=false`) to reach realistic
  edge density before profiling

**Isolated op benches missing — can't identify hot path without them:**
- `CrossStore::scale_all` alone (called every tick for decay)
- `CrossStore::prune_inactive` alone (called every tick)
- `CrossStore::apply_increments` / `strengthen` alone (training path)
- All three need to vary `n_edges` independently of kernel count: 1k, 10k, 100k, 1M

**Correctness at scale:**
- Cross-modal Hebbian convergence not validated beyond toy examples
- `require_class_match=false` path untested at scale

## Profiling results (2026-08-08)

Ran `cross_scale_all` bench under samply. 595 samples. Call tree:

| Symbol | Total | Self |
|--------|-------|------|
| `sokm_kernel::activation::gaussian` | 86% | **86%** |
| `CrossEdgeStore::prune_below` | 1.0% | — |
| `CrossEdgeStore::scale_all` | 0.2% | — |
| `CrossEdgeStore::apply_increments` | 0.2% | — |

**CrossEdgeStore is not the hot path.** Gaussian activation (intra-modal kernel
scoring) consumes 86% of tick time. Cross-store ops are <2% combined.

Consequences:
- The HashMap merge regression (5–28% at 1000+ kernels) was real but irrelevant —
  `scale_all` and `prune` are too cheap to matter regardless of representation
- `CompactCrossStore` / SoA refactor would not meaningfully improve throughput
- The actual performance target is `sokm_kernel::activation::gaussian`
- Memory footprint of CrossEdgeStore still matters at 100M+ edges, but that is a
  memory problem not a CPU problem — address separately if/when edge count warrants it

See `.claude/design/compact-cross-store.md` — demoted to memory-only concern,
not a performance concern. Do not prioritise for 0.4.0.

## Plan: before any storage representation change

### Step 1 — Bench additions (done)
Isolated op benches and large-scale tick bench added to
`crates/sokm-multimodal/benches/gestalt.rs`:
- `cross_scale_all` — n_edges: 1k/10k/100k/500k
- `cross_prune_inactive` — same, p1=u64::MAX (scan cost, no removal)
- `cross_apply_increments` — n_edges: 1k/10k/100k
- `gestalt_tick_large` — n: 5k/10k × d: 16/64
- `gestalt_tick_dense` — require_class_match=false, saturated cross edges

### Step 2 — Install samply
```bash
cargo install samply
```

### Step 3 — Build release bench binary
```bash
cargo build --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml \
  --release --bench gestalt
```

### Step 4 — Profile each isolated op
Run each separately to get a clean flamegraph:
```bash
samply record ./target/release/deps/gestalt-* --bench cross_scale_all
samply record ./target/release/deps/gestalt-* --bench cross_prune_inactive
samply record ./target/release/deps/gestalt-* --bench cross_apply_increments
samply record ./target/release/deps/gestalt-* --bench gestalt_tick_large
samply record ./target/release/deps/gestalt-* --bench gestalt_tick_dense
```
Each opens Firefox Profiler. Record: where time goes (HashMap internals? iteration?
allocation? scoring?).

### Step 5 — Read old sokm-rs SoA design
```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-rs log --oneline | head -20
git -C /Users/geronimo/dev/projects/sokm/sokm-rs grep -n "SoA\|soa\|compact" -- "*.rs" | head -40
```
Understand what was designed, why it was replaced or abandoned.

### Step 6 — Size projection
From profiling data + realistic `p1` / co-activation rate: estimate steady-state
edge count at 10k / 100k kernels. Answer: does current HashMap hit the wall before
realistic workload ceiling?

### Step 7 — Decision
Only then: confirm, modify, or abandon `.claude/design/compact-cross-store.md`.
Treat that doc as a sketch until this plan is complete.
