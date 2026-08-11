# Plan Prompt: B23 — Cross-Modal Retrieval Benchmark (R@K, MedR, MRR)

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `feat/cross-modal-eval-benchmark` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- No end-to-end retrieval benchmark exists
- All performance claims are theoretical
- SOTA reference: `docs/sota/cross-modal-evaluation.md` — R@K, MedR, MRR definitions, benchmark construction guidance
- `.claude/note-no-benchmark-no-large-scale.md` — existing bench limitations

**Prerequisites:** B14 (bench harness), B15–B19 (algorithm stable), B22 (mmap — optional but useful for large-scale eval).

**Why this item exists:**
Gates validation of mmap (B22), importance-weighted extinction (B19), activation fn selection (B15), and any future algorithm changes. Without R@K numbers, claims of improvement are unverifiable.

## Goal

Build a synthetic cross-modal retrieval benchmark in `examples/eval_cross_modal.rs`:
1. Generate N paired (modal1, modal2) samples — e.g. 2D Gaussian clusters, each cluster = one class
2. Train `ModalNetwork` on 70% of pairs
3. Evaluate on 30%: for each modal1 query, rank all modal2 candidates by `recall_from` score
4. Compute R@1, R@5, R@10, MedR, MRR
5. Print results table to stdout

Success criteria:
- `cargo run --example eval_cross_modal` runs without error
- R@1 > 0.5 on a simple 10-class synthetic dataset (sanity check)
- Output includes both modal1→modal2 and modal2→modal1 directions (symmetry check)
- Runtime < 10 seconds for N=1000 pairs

Breaking changes: none (example only)

## Plan

Plan file to write: `.claude/plans/2026-08-11-cross-modal-eval-benchmark.md`

**Key decisions (from sota doc):**
- Synthetic data: 10 Gaussian clusters, D=8 per modality, σ_cluster=0.2 — small enough for fast training, distinct enough for non-trivial retrieval
- R@K: for each query, correct if ground-truth pair is in top-K recall results
- MedR: median rank of correct answer across all queries
- Fixed seed for reproducibility
- Output format: markdown table printed to stdout

**Files to read before writing tasks:**
- `docs/sota/cross-modal-evaluation.md` — metric definitions and benchmark construction (authoritative)
- `crates/sokm-multimodal/src/network.rs` — `ModalNetwork::recall_from` or equivalent API
- `crates/sokm-multimodal/examples/` — existing examples for style reference

**Do NOT change:**
- Production code

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-cross-modal-eval-benchmark.md`

Execution prompt: `.claude/prompts/wave-5/23-cross-modal-retrieval-benchmark-execution.md`
