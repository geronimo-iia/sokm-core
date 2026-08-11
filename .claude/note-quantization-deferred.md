# Quantization — Deferred

**Decision:** Not pursued. No concrete bottleneck justifies the complexity.

## Why LLM-style quantization doesn't apply

LLMs: bottleneck is memory bandwidth loading static weight tensors → int8/int4 reduces
bandwidth, dot products tolerate rounding error.

sokm-core: bottleneck is O(N·D) Euclidean distance + Gaussian `exp(-d²/σ²)` per kernel
per tick. Kernels are **dynamic** (grow/extinct). No static weight tensor to quantize.
LLVM already auto-vectorises the Gaussian loop at -O3 (see `docs/decisions/0.3.0/simd-not-recommended.md`).

## What would actually help (if bottleneck is ever measured)

**f32 centroids** — halves centroid memory, enables AVX2 8×f32 vs 4×f64. Risk: kernels
near the θ_k=0.1 growth threshold could flip (relative error f32 ~6×10⁻⁸ vs f64 ~1×10⁻¹⁵).
Tolerable for scoring; needs measurement at growth boundaries. No library required.

**ANN indexing** — skip scoring distant kernels. Library: `hnsw_rs` (pure Rust, mature).
O(log N) instead of O(N) for the scoring path only — growth check still requires a full pass.

**int8 centroid quantization** — resolution ~0.024 per step in [−3, 3], shifts Gaussian
activations by up to ~0.02. Near θ_k=0.1 boundary this is significant. No off-the-shelf
Rust library; would be DIY dequantize-score-requantize. Not worth it before f32 is measured.

## Prerequisite before any of the above

Profile a real workload. Determine whether the hot path is centroid scoring or Hebbian
propagation. Quantization / f32 helps scoring; ANN helps scoring; neither helps propagation.

## Status

Deferred until a benchmark shows the current path insufficient. Revisit after Step 3
(async binding) when realistic workload sizes become clearer.
