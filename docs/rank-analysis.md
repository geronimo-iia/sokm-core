# rank_analysis example

Inspects the weight matrix structure of `CrossEdgeStore` after training by computing
a thin SVD for each registered directed cross edge.

## Running

```
cargo run --example rank_analysis -p sokm-multimodal
```

The example ships with a synthetic scenario (3 class groups, 70 ticks). To analyse a
real trained network, replace the training phase in `main()` with a network loaded from
your own snapshot.

## Output

```
=== AN-3 CrossEdgeStore Rank Analysis ===

kernels: modality-0=3, modality-1=3
cross edges a→b: 3
cross edges b→a: 3

  a→b:
    matrix        : 3×3  (edges=3, density=33.33%)
    numerical rank: 3 / 3  (threshold 1e-9)
    effective rank: 3 / 3  (95% energy)
    low-rank ratio: 1.000
    top-10 σ      :  0.9823  0.9801  0.9744
```

One block per registered cross edge direction. Each block reports:

| Field | Meaning |
|-------|---------|
| `matrix` | Shape and fill density of the materialised weight matrix |
| `numerical rank` | Number of singular values above 1e-9 |
| `effective rank` | Fewest singular values that capture 95% of total energy |
| `low-rank ratio` | `effective_rank / min(rows, cols)` — the key signal |
| `top-10 σ` | Leading singular values in descending order |

## What to look for

**Effective rank ≈ number of class groups (K).** After training on K distinct classes,
the weight matrix should be near-diagonal or block-diagonal with K blocks. Each block
corresponds to one class. `effective_rank` should converge toward K, not toward
`min(rows, cols)`.

**Low-rank ratio decreases as the network grows.** More training → more kernels per
modality (N ↑), K stays bounded by the task → `K / N` shrinks. A falling ratio over
successive snapshots confirms the network is specialising correctly.

**Density reflects sparsity of co-activation.** Low density with high numerical rank
means many distinct kernel pairs co-activated across classes — expected in a well-trained
multi-class network. High density with low rank would indicate redundant kernels.

**Synthetic results are not representative.** The built-in scenario grows only 1–3
kernels per modality, producing a 1×1 or 3×3 matrix. Rank conclusions require ≥ 100
kernels per modality on real data.
