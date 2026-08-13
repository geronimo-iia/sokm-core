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
| `sigma_0` | 1.2 | CLIP unit vectors: inter-class ‖x-c‖² ≈ 1.4 → score ≈ 0.38 < theta_k |
| `theta_k` | 0.55 | Intra-class score ≈ 0.76 > 0.55 → activates; inter < 0.55 → grows |
| `require_class_match` | true | Cross edges form only between same-relation kernels |
| epochs | 5 | Sufficient for Hebbian consolidation at 2 classes |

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

With only 2 classes, random R@1 ≈ 0.5 (one of two kernels). A well-trained
network should reach R@1 > 0.8. The meaningful signal is how quickly Hebbian
binding consolidates — kernel count and cross-edge count after training are
as informative as the retrieval metrics.

Expected behaviour: premise and hypothesis embeddings for entailment pairs
cluster tightly in CLIP space (high cosine similarity); contradiction pairs
are more dispersed. The network should grow 1–3 kernels per class and form
stable cross-edges after 3–5 epochs.

## Files

| File | Description |
|------|-------------|
| `prepare_snli.py` | Stream SNLI, compute CLIP text embeddings, write `snli_embeddings.bin` |
| `eval_snli.rs` | Rust evaluation — copy to `crates/sokm-multimodal/examples/` to run via cargo |
| `snli_embeddings.bin` | Generated binary — not committed (see `.gitignore`) |
