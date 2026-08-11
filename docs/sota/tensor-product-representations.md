# Tensor Product Representations — Smolensky 1990

## Source

**Paper:** Smolensky 1990 — "Tensor Product Variable Binding and the Representation of Symbolic Structures in Connectionist Systems"  
Artificial Intelligence 46(1–2), 159–216  
DOI: https://doi.org/10.1016/0004-3702(90)90007-M

**Follow-up:** Smolensky & Legendre 2006 — "The Harmonic Mind: From Neural Computation to Optimality-Theoretic Grammar"  
MIT Press

**Holographic reduced representations:** Plate 1995 — "Holographic Reduced Representations"  
IEEE Transactions on Neural Networks 6(3), 623–641  
DOI: https://doi.org/10.1109/72.377968

---

## What tensor product representations are

Smolensky's proposal: bind a **role** vector `r` and a **filler** vector `f` by taking their tensor product `f ⊗ r`. The binding is a matrix (or higher-order tensor for deeper structures). Retrieval unbinds by projecting: `(f ⊗ r) · r ≈ f` when role vectors are orthogonal.

Example: to represent "red fills the colour role of object A", compute `red ⊗ colour_A`. To retrieve the colour of object A, compute `binding · colour_A ≈ red`.

The full representation of a structured object is the sum of its role-filler bindings:
```
object_A = red ⊗ colour_A + square ⊗ shape_A + large ⊗ size_A
```

Retrieval is linear — the sum can be queried for any role independently.

---

## sokm's cross-edge store is a sparse tensor product

This is the key insight. The cross-edge store `CrossEdgeStore` with weights `w(i,j)` is a sparse matrix `W` of shape `(modal1_kernels × modal2_kernels)`. The `recall_from()` operation computes:

```
result_j = Σ_i  w(i,j) · score_i(x)  · gamma
```

This is exactly the tensor product retrieval operation `W · score_vector`. The cross-edge matrix `W` is the tensor product of modal1 and modal2 kernel activations, accumulated over training.

In Smolensky's terms:
- Modal1 kernel `i` is a **role** vector (the "cue" modality)
- Modal2 kernel `j` is a **filler** vector (the "recalled" modality)
- `w(i,j)` is the `(i,j)` entry of the role-filler binding matrix
- `recall_from()` is the unbinding operation

---

## Using this for analysis

### 1. Rank analysis of the cross-edge matrix

If the cross-modal associations are low-rank (few independent binding patterns), the cross-edge matrix `W` has low effective rank. This can be measured by computing the singular value decomposition of `W` and checking how many singular values are significant.

Low rank means: the cross-modal associations can be compressed. High rank means: the associations are complex and require the full matrix.

For sokm, this analysis answers: "how many independent cross-modal concepts has the system learned?" The number of significant singular values is the effective dimensionality of the learned cross-modal space.

### 2. Compressed cross-edge store via SVD

If `W` is low-rank with rank `k`, it can be approximated as `W ≈ U · S · Vᵀ` where `U` is `(modal1_kernels × k)`, `S` is `(k × k)`, `V` is `(modal2_kernels × k)`. Storage: `k · (modal1_kernels + modal2_kernels + k)` instead of `modal1_kernels · modal2_kernels`.

For large kernel counts (>500 per modality), this compression can be significant. The approximation error is bounded by the sum of dropped singular values.

**Implementation path**: after training, call `W.svd(k)` to get the compressed representation. Replace `CrossEdgeStore` with two dense matrices `U` and `V`. `recall_from()` becomes `V · (Uᵀ · score_vector)` — two matrix-vector products instead of a sparse matrix-vector product.

This is a post-training compression, not an online operation. It belongs in `sokm-rs` as a `compress_cross_edges(rank: usize)` operation on `ModalNetwork`.

### 3. Holographic reduced representations as an alternative

Plate (1995) proposes using circular convolution instead of tensor products for binding. The advantage: the binding of two d-dimensional vectors is also d-dimensional (no dimensionality explosion). The disadvantage: retrieval is approximate.

For sokm, this suggests an alternative cross-edge representation: instead of storing a sparse `(modal1_kernels × modal2_kernels)` matrix, store a single d-dimensional "binding vector" per modality pair, computed as the circular convolution of the modal1 and modal2 activation vectors. This would reduce the cross-edge store from `O(N²)` to `O(N·d)` space.

This is a significant architectural change — not recommended for the current roadmap, but worth noting as a long-term direction if kernel counts become very large (>10,000 per modality).

---

## Practical recommendation

**Near-term (post Step 4)**: implement rank analysis as a diagnostic tool in `sokm-rs`. After training, compute the effective rank of each `CrossEdgeStore`. If rank << min(modal1_kernels, modal2_kernels), the cross-modal associations are compressible and the training has converged to a structured representation.

**Medium-term (Step 5 or later)**: implement SVD compression as an optional post-training step. Useful for deployment when memory is constrained.

**Long-term**: consider holographic reduced representations if kernel counts exceed ~5,000 per modality and the `O(N²)` cross-edge store becomes a memory bottleneck.

---

## What tensor product representations cannot do for sokm

Tensor products are a static, offline analysis tool. They cannot replace sokm's online Hebbian learning — the tensor product framework assumes you know all role-filler bindings in advance. sokm's cross-edge store is the online, incremental approximation of the tensor product matrix, built from experience. The tensor product framework is useful for analysing what sokm has learned, not for replacing how it learns.
