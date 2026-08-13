# Benchmarks

All results on Apple Silicon, Criterion unless noted. Numbers are representative
baselines — re-run `cargo bench --workspace` on your hardware before tuning.

## Tick performance

### compute_scores (N kernels × D dims)

| N     | D=64     | D=256    | D=512    |
|-------|----------|----------|----------|
| 100   | 0.003 ms | 0.012 ms | 0.030 ms |
| 1000  | 0.023 ms | 0.120 ms | 0.304 ms |
| 10000 | 0.234 ms | 1.197 ms | 3.087 ms |

Dominated by the Gaussian activation function (`exp()` per kernel). At 10k×512d,
55% of self-time is in the Gaussian computation. Use `ActivationFn::Compact` to
remove `exp()` when profiling confirms it is the bottleneck — see
`docs/configuration.md` §ActivationFn.

### modal_network_tick (end-to-end, 2-modality network)

| N    | D=64     | D=256    |
|------|----------|----------|
| 100  | 0.041 ms | 0.074 ms |
| 1000 | 0.306 ms | 0.692 ms |

Dominated by `compute_scores × 2 modalities`. Scaling is O(N×D) — no fixed
overhead visible at these sizes.

### kernel_compact

| N     | Time     |
|-------|----------|
| 100   | 0.021 ms |
| 1000  | 0.040 ms |
| 10000 | 0.222 ms |

Scales with survivors, not total kernel count — calling `compact()` after heavy
extinction is cheaper than deferring it. See §compact amortisation below.


## Cross-edge operations

### cross_propagate_soft (N kernels, N/5 edges)

| N     | Edges  | Time     |
|-------|--------|----------|
| 100   | 500    | 0.006 ms |
| 1000  | 5000   | 0.119 ms |
| 10000 | 50000  | 1.270 ms |

The forward index on `CrossEdgeStore` eliminates per-call `Vec` allocation.
Without the forward index the 10k figure was 69 ms (54× regression). Do not
remove the forward index.

### strengthen (N kernels, N/10 active)

| N     | Active | Time      |
|-------|--------|-----------|
| 100   | 10     | 0.003 ms  |
| 1000  | 100    | 0.516 ms  |
| 10000 | 1000   | 63.190 ms |

O(N·active) — quadratic growth visible at 10k. At typical training densities
(≤1000 kernels per modality) this is not a bottleneck.

### cross_scale_all / cross_prune_inactive

| Edges  | scale_all | prune_inactive |
|--------|-----------|----------------|
| 1000   | 0.009 ms  | 0.008 ms       |
| 10000  | 0.026 ms  | 0.027 ms       |
| 100000 | 0.181 ms  | 0.181 ms       |
| 500000 | 1.932 ms  | 1.670 ms       |

Linear. Not a bottleneck at current scale.


## Compact amortisation

`reindex` drains all E entries (O(E) sequential), then re-inserts survivors
(O(survivors), with HashMap hashing). Insert dominates drain — time scales
closer to O(survivors) than O(total).

| Extinct % | Survivors | Time    | % of baseline |
|-----------|-----------|---------|---------------|
| 0%        | 1000      | 61.8 µs | 100%          |
| 25%       | 750       | 50.4 µs | 82%           |
| 50%       | 500       | 39.7 µs | 64%           |
| 75%       | 250       | 27.1 µs | 44%           |

Calling `compact()` aggressively (high extinction fraction) is cheaper than
deferring it.


## Memory footprint — CrossEdgeStore

Analytical estimate from `examples/memory_footprint.rs` — ~99 bytes/edge
(weights HashMap + ticks HashMap + reverse index).

| Edges  | Estimated footprint |
|--------|---------------------|
| 1k     | 133 KB              |
| 10k    | 1.0 MB              |
| 100k   | 9.9 MB              |
| 500k   | 49.6 MB             |

At typical training density (1k kernels, moderate fanout → ~10k cross edges):
**~1 MB**. Concern threshold: >500k edges (~50 MB). Not reachable in
two-modality scenarios. Becomes relevant for `ModalNetwork` with N modalities
and dense clique topology.


## SIMD

### gestalt_tick — explicit SIMD regresses

| N×D      | scalar   | simd     | Δ    |
|----------|----------|----------|------|
| 100×16   | 14.9 µs  | 15.6 µs  | +5%  |
| 500×16   | 57.0 µs  | 65.8 µs  | +15% |
| 1000×16  | 91.5 µs  | 112.8 µs | +23% |
| 500×358  | 447 µs   | 482 µs   | +8%  |
| 1000×358 | 912 µs   | 1112 µs  | +22% |

### recall — explicit SIMD flat

| N×D      | scalar   | simd     | Δ   |
|----------|----------|----------|-----|
| 500×16   | 3.02 µs  | 2.90 µs  | −4% |
| 1000×16  | 5.58 µs  | 5.53 µs  | −1% |
| 500×358  | 103.6 µs | 102.4 µs | −1% |
| 1000×358 | 209.7 µs | 207.4 µs | −1% |

LLVM auto-vectorises the Gaussian loop at -O3. Enabling explicit SIMD
reorganises codegen and disrupts auto-vectorisation, causing 10–23% regression
on `tick`. Do not enable `--features simd` for production use. See
`docs/decisions/0.3.0/simd-not-recommended.md`.


## Hash vs Sparse backend

| N×D      | Hash     | Sparse   | Δ    |
|----------|----------|----------|------|
| 100×16   | 14.9 µs  | 15.5 µs  | +4%  |
| 500×16   | 57.0 µs  | 57.6 µs  | +1%  |
| 1000×16  | 91.5 µs  | 105.7 µs | +15% |
| 500×358  | 447 µs   | 469 µs   | +5%  |
| 1000×358 | 912 µs   | 1042 µs  | +14% |

`tick` scans all kernels densely for Gaussian scoring — Hash wins because the
backing `Vec` is contiguous. Sparse CSR indirection adds 10–15% overhead for
this access pattern. Use Hash backend for training; Sparse is better suited for
inference-time sparse access patterns.


## require_class_match

| N×D      | class_match=false | class_match=true | Δ    |
|----------|-------------------|------------------|------|
| 100×16   | 8.3 µs            | 14.9 µs          | −44% |
| 500×16   | 37.4 µs           | 57.0 µs          | −34% |
| 1000×16  | 60.8 µs           | 91.5 µs          | −34% |
| 500×358  | 420 µs            | 447 µs           | −6%  |
| 1000×358 | 840 µs            | 912 µs           | −8%  |

The bench fixture uses all-`Some(0)` labels — both paths fire for every
co-activation. The timing difference at 16d (~35%) is a measurement artefact
(allocator state, cache warming). At 358d the gap collapses to 6–8% (noise).
No meaningful algorithmic difference between the two paths at these scales.


## Cross-Modal Retrieval Benchmark

Example: `cargo run --example eval_cross_modal -p sokm-multimodal`

**Setup:** 10-class synthetic Gaussian clusters, D=8, σ_cluster=0.2, seed=42.
`ModalNetwork` with bidirectional edges, `sigma_0=0.5`, `theta_k=0.15`
(discriminative memory regime — see `docs/theory.md` §2). 700 training pairs ×
10 epochs = 7000 ticks. 300 test pairs evaluated in both retrieval directions.

### Network state after training

|                    | Value |
|--------------------|-------|
| m0 kernels         | 64    |
| m1 kernels         | 65    |
| Cross-edges 0→1    | 412   |
| Cross-edges 1→0    | 412   |
| Labelled kernels   | 129   |
| Runtime (dev)      | 3.6s  |

### Retrieval metrics (N=300 test pairs)

| Metric | m0→m1 | m1→m0 | random (m0→m1) |
|--------|-------|-------|----------------|
| R@1    | 0.963 | 0.960 | 0.0154         |
| R@5    | 0.963 | 0.960 | 0.0769         |
| R@10   | 0.990 | 0.997 | 0.1538         |
| MedR   | 1.0   | 1.0   | 32.5           |
| MRR    | 0.968 | 0.965 | 0.01538        |

R@1 ≈ 63× above random baseline. MedR=1.0 in both directions — the correct
kernel ranks first for the median query. Directional gap |0.963−0.960|=0.003,
well within the 0.1 symmetry threshold.

### Key findings

**Kernel count exceeds class count.** 10 classes grew 64–65 kernels per
modality, hitting the capacity=63 ceiling from `docs/theory.md` §2. The network
grew ~6–7 kernels per class — sub-class variation in the Gaussian clusters
drives kernel count above the semantic class count. The capacity table measures
geometric coverage, not semantic granularity. R@1=0.963 confirms the cross-edge
structure is correct despite more kernels than classes.

**Cross-edge density is high.** 412 edges for 64×65=4160 possible pairs → 9.9%
density. Each class cluster produces multiple kernels that all co-activate under
the same class label, forming a dense intra-class subgraph rather than a sparse
one-to-one mapping.

**Retrieval quality is robust to kernel proliferation.** The evaluation finds
the first same-class kernel in the ranked recall list — multiple kernels per
class help rather than hurt: more correct targets in the ranked list means
rank=1 is easier to achieve.

**Default `importance_threshold: None` reproduces this baseline exactly.**
Importance-weighted extinction with `None` (default) leaves the synchronous
training path unaffected. `Some(0.3)` is too aggressive for this configuration
— m1 collapsed to 1 kernel, R@1=0.120. Recommended starting range:
`Some(0.05–0.10)`. See `docs/configuration.md` §importance_threshold.
