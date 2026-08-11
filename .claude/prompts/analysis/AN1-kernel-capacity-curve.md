# Analysis Prompt: AN-1 — Kernel Capacity Curve vs σ / θ_k

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
No code changes. Analysis output: a doc or experiment script.

**SOTA reference:** `docs/sota/modern-hopfield-networks.md` §"capacity analysis"
**Backlog ref:** `.claude/sota/improvement-backlog.md` AF-2

**What the analysis answers:**
Modern Hopfield capacity: `O(exp(D))` for β→∞. sokm uses Gaussian kernels — effective capacity is σ-dependent and lower. No capacity curve exists for sokm.

## Goal

Empirically measure: for a fixed D, what is the maximum number of distinct patterns (recall rate > 90%) sokm can store as a function of σ and θ_k?

Steps:
1. Write `examples/capacity_experiment.rs` — sweeps σ ∈ [0.1, 1.0] and θ_k ∈ [0.05, 0.5] at D=8
2. For each (σ, θ_k): generate N random unit vectors, train until kernel count stabilizes, measure R@1
3. Find max N where R@1 > 0.9
4. Plot (σ, θ_k, max_N) — print as a CSV table to stdout

Output: a one-page analysis doc `.claude/sota/capacity-analysis.md` with the table and takeaways for default `KernelConfig` values.

## No plan file needed

This is an analysis task. Write the experiment script and doc directly. No `.claude/plans/` entry.

## Output

- `examples/capacity_experiment.rs`
- `.claude/sota/capacity-analysis.md` with results and recommended σ / θ_k defaults
