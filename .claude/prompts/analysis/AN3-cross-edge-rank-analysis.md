# Analysis Prompt: AN-3 — Cross-Edge Store Rank Analysis (SVD Diagnostic)

## Context

No code changes (diagnostic tool only). Output: a doc and an optional example script.

**SOTA reference:** `docs/sota/tensor-product-representations.md` §"Rank analysis of the cross-edge matrix"
**Backlog ref:** `.claude/sota/improvement-backlog.md` AN-3

**What the analysis answers:**
Is the `CrossEdgeStore` weight matrix low-rank after training? If effective rank << min(|modal1|, |modal2|), SVD compression (B23 prerequisite path) becomes viable.

## Goal

Write a diagnostic tool `examples/rank_analysis.rs` that:
1. Loads a trained `ModalNetwork` (or builds a synthetic one)
2. Extracts `CrossEdgeStore` weight matrix for each directed edge pair
3. Computes SVD (use `nalgebra` or `ndarray-linalg`)
4. Reports: matrix shape, rank, top-10 singular values, effective rank at 95% energy

Output: `.claude/sota/rank-analysis-notes.md` documenting:
- Whether low-rank structure appears in practice
- At what N it becomes worth compressing
- Recommendation: defer SVD compression (B23-extension) until rank analysis on real training data confirms compressibility

## No plan file needed

Analysis task. Write script and doc directly. Add `nalgebra` or equivalent as a dev-dependency if needed (check workspace first).
