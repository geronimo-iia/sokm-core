# MS-COCO Cross-Modal Retrieval

Evaluates sokm-multimodal's cross-modal associative memory on real image-caption pairs
using CLIP ViT-B/32 embeddings (D=512, L2-normalised).

## What this measures

A `ModalNetwork` with two modalities (image, text) is trained on 70% of MS-COCO
validation pairs. Each pair is presented with its dominant COCO category as the class
label. After training, the network is evaluated on the remaining 30%: given an image
embedding, retrieve the correct text kernel (and vice versa) via learned cross-modal
Hebbian edges.

Metrics: R@1, R@5, R@10, MedR, MRR — same protocol as the synthetic benchmark in
`eval_cross_modal.rs`, directly comparable.

This is a coarse-class retrieval task (80 COCO categories). It tests whether
cross-modal Hebbian binding generalises within a category across unseen pairs — not
fine-grained instance retrieval.

## How to run

**Step 1 — prepare embeddings (once):**

```bash
cd docs/experiments/coco-cross-modal
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python prepare_coco.py --out coco_clip.bin --n 5000
```

This downloads MS-COCO validation split via HuggingFace datasets (~1 GB on first run,
cached afterwards), runs CLIP ViT-B/32 inference, and writes `coco_clip.bin` (~20 MB
for 5000 pairs). GPU is used automatically if available.

**Step 2 — run the evaluation:**

Copy `eval_coco.rs` into the crate examples folder and run via cargo:

```bash
cp eval_coco.rs ../../../crates/sokm-multimodal/examples/eval_coco.rs
cargo run -p sokm-multimodal --example eval_coco -- \
    docs/experiments/coco-cross-modal/coco_clip.bin
```

Or run standalone with rustc (requires sokm crates on the library path).

If `coco_clip.bin` is not found, the program exits cleanly with a message — it does
not fail CI.

## Config

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `sigma_0` | 1.2 | CLIP unit vectors: inter-class ‖x-c‖² ≈ 1.4 → score ≈ 0.38 < theta_k |
| `theta_k` | 0.55 | Novelty gate: intra-class score ≈ 0.76 > 0.55 → activates; inter < 0.55 → grows |
| `require_class_match` | true | Cross edges form only between same-category kernels |
| epochs | 5 | Sufficient for Hebbian consolidation at 80 classes |

See the comment block at the top of `eval_coco.rs` for the full derivation.

## Results

*Run `prepare_coco.py` and `eval_coco.rs` to populate this table.*

| Metric | img→txt | txt→img | random (img→txt) |
|--------|---------|---------|-----------------|
| R@1    | —       | —       | —               |
| R@5    | —       | —       | —               |
| R@10   | —       | —       | —               |
| MedR   | —       | —       | —               |
| MRR    | —       | —       | —               |

## Interpretation

Expected R@1 range: 0.3–0.6 depending on kernel consolidation and class balance.
This is substantially lower than the synthetic benchmark (R@1 ≈ 0.96) — the gap is
expected and informative:

- Synthetic data has perfectly separated Gaussian clusters; COCO categories overlap
  in embedding space (a "dog" and a "cat" image are closer in CLIP space than two
  random synthetic clusters)
- SOKM uses coarse class labels — within a category, intra-class variation is high
- No fine-tuning, no contrastive loss — pure Hebbian binding on pre-trained embeddings

The benchmark is honest about what SOKM does: incremental associative learning from
a stream, not optimised retrieval. The comparison to random baseline is the meaningful
signal.

## Files

| File | Description |
|------|-------------|
| `prepare_coco.py` | Download MS-COCO, compute CLIP embeddings, write `coco_clip.bin` |
| `requirements.txt` | Python deps for `prepare_coco.py` |
| `eval_coco.rs` | Rust evaluation — copy to `crates/sokm-multimodal/examples/` to run via cargo |
| `coco_clip.bin` | Generated binary — not committed (see `.gitignore`) |
