# SNLI Cross-Modal Retrieval

Evaluates sokm-multimodal's cross-modal associative memory on premise-hypothesis
pairs from the Stanford Natural Language Inference corpus, using CLIP ViT-B/32
text embeddings (D=512, L2-normalised).

## What this measures

A `ModalNetwork` with two modalities (premise, hypothesis) is trained on 70% of
SNLI pairs. Each pair is presented with its semantic relation as the class label:
entailment (0) or contradiction (1). Neutral and unlabelled pairs are skipped.

After training, the network is evaluated on the remaining 30%: given a premise
embedding, retrieve the correct hypothesis kernel (and vice versa) via learned
cross-modal Hebbian edges.

Metrics: R@K, MedR, MRR — same protocol as the synthetic benchmark in
`eval_cross_modal.rs`, directly comparable.

This is a 2-class retrieval task. It tests whether cross-modal Hebbian binding
generalises within a semantic relation type across unseen pairs.

## How to run

**Step 1 — prepare embeddings (once):**

```bash
cd docs/experiments/snli-cross-modal
uv run prepare_snli.py --out snli_embeddings.bin --n 1000
```

Streams SNLI from HuggingFace — no full dataset download. Encodes premise and
hypothesis with CLIP ViT-B/32 text encoder. Writes `snli_embeddings.bin` (~4 MB
for 1000 pairs). GPU used automatically if available.

**Step 2 — run the evaluation:**

```bash
cp eval_snli.rs ../../../crates/sokm-multimodal/examples/eval_snli.rs
cargo run -p sokm-multimodal --example eval_snli -- \
    docs/experiments/snli-cross-modal/snli_embeddings.bin
```

If `snli_embeddings.bin` is not found, the program exits cleanly — does not fail CI.

## Config

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `sigma_0` | 1.5 | Empirical — see note below |
| `theta_k` | 0.85 | Empirical — see note below |
| `require_class_match` | true | Cross edges form only between same-relation kernels |
| epochs | 5 | Sufficient for Hebbian consolidation at 2 classes |

**Note on config at D=512:** `docs/theory.md` §2 establishes the σ/θ_k capacity
curve for D=8 only. At D=512, pairwise distances concentrate near a constant
value (curse of dimensionality), so the table does not apply and no
theory-guided starting point exists for `sigma_0` and `theta_k`. The values
above are empirically derived. For D > 32, Hoya §3.4 recommends an adaptive
per-kernel σ update rule as the correct lever — fixed `sigma_0` is a
simplification. Config tuning at this dimensionality should be treated as
experimental until validated benchmarks exist.

## Results

*Run `prepare_snli.py` and `eval_snli.rs` to populate this table.*

| Metric | p→h | h→p | random (p→h) |
|--------|-----|-----|-------------|
| R@1    | —   | —   | —           |
| R@5    | —   | —   | —           |
| R@10   | —   | —   | —           |
| MedR   | —   | —   | —           |
| MRR    | —   | —   | —           |

## Interpretation

With only 2 classes, random R@1 = 1/n_kernels (not 0.5 — depends on how many
hypothesis kernels the network grows). A well-trained network should reach
R@1 significantly above random. The meaningful signal is kernel consolidation:
if the network grows many kernels per class (e.g. 20+ for 2 classes), the
config is under-consolidated and `theta_k` should be raised.

Expected behaviour at D=512: CLIP text embeddings for entailment pairs are
tightly clustered (cosine similarity ≈ 0.85–0.95); contradiction pairs are
more dispersed (≈ 0.5–0.75). The network should grow a small number of kernels
per class. If kernel count is high, raise `theta_k`. If cross-edge count is
low or zero, lower `theta_k` or increase epochs.

Kernel count and cross-edge count printed after training are the primary
diagnostic — check these before interpreting R@K.

## Files

| File | Description |
|------|-------------|
| `prepare_snli.py` | Stream SNLI, compute CLIP text embeddings, write `snli_embeddings.bin` |
| `eval_snli.rs` | Rust evaluation — copy to `crates/sokm-multimodal/examples/` to run via cargo |
| `snli_embeddings.bin` | Generated binary — not committed (see `.gitignore`) |
