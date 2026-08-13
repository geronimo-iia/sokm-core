#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "datasets>=2.14",
#   "transformers>=4.35",
#   "torch>=2.0",
#   "numpy>=1.24",
#   "scikit-learn>=1.3",
# ]
# ///
"""
Prepare SNLI cross-modal embeddings for eval_snli.rs.

Streams the SNLI training split from HuggingFace (no full download), encodes
premise and hypothesis with CLIP ViT-B/32 text encoder, and writes
snli_embeddings.bin.

Each valid pair: premise embedding + hypothesis embedding + entailment label.
Only entailment (label=0), contradiction (label=2) pairs are kept — neutral
(label=1) and unlabelled (label=-1) are skipped. The two labels map to
class 0 and class 1 respectively, giving clean cross-modal binding signal.

Usage:
    uv run prepare_snli.py [--out snli_embeddings.bin] [--n 1000] [--batch 64] [--pca D]

Output binary format (little-endian):
    magic:               [u8; 8]  = b"SOKMSNLI"
    n_pairs:             u64
    dim:                 u64      = 512 (or D when --pca D is set)
    premise_embeddings:  f32 × (n_pairs × dim)   L2-normalised
    hypothesis_embeddings: f32 × (n_pairs × dim) L2-normalised
    class_labels:        u32 × n_pairs            0=entailment  1=contradiction

When --pca D is set: embeddings are projected to D dimensions via joint PCA
(premise + hypothesis together), then re-normalised (L2). dim=D is written in
the header. κ calibration hints are printed to stdout.
"""
import argparse
import math
import struct
from pathlib import Path

import numpy as np

MAGIC = b"SOKMSNLI"
DIM = 512  # CLIP ViT-B/32 text encoder output dimension

# SNLI labels: 0=entailment, 1=neutral, 2=contradiction, -1=unlabelled
# Keep only entailment and contradiction — map to class 0 and 1
LABEL_MAP = {0: 0, 2: 1}


def _print_vmf_hints(premise_embs: np.ndarray, hyp_embs: np.ndarray,
                     labels: np.ndarray, d: int) -> None:
    """Print per-class vMF κ ML estimate and derived sigma_0 / theta_k hints.

    Banerjee et al. 2005, Eq 7:
        r̄ = ‖mean(x_i)‖
        κ̂ = r̄(D − r̄²) / (1 − r̄²)
    """
    CLASS_NAMES = {0: "entailment", 1: "contradiction"}
    SIGMA_OLD = 0.5  # baseline used at D=512
    THETA_OLD = 0.10

    print("\nvMF calibration hints (projected embeddings, per class):")
    print(f"  {'class':<14} {'r̄':>6}  {'kappa':>8}  {'sigma_0':>8}  {'theta_k':>8}")

    all_embs = np.concatenate([premise_embs, hyp_embs], axis=0)
    all_labels = np.concatenate([labels, labels], axis=0)

    for cls, name in CLASS_NAMES.items():
        mask = all_labels == cls
        if mask.sum() == 0:
            continue
        vecs = all_embs[mask]  # already L2-normalised
        r_bar = float(np.linalg.norm(vecs.mean(axis=0)))
        kappa = r_bar * (d - r_bar ** 2) / (1.0 - r_bar ** 2) if r_bar < 1.0 else float("inf")
        sigma_0 = math.sqrt(2.0 / kappa) if kappa > 0 else float("inf")
        # theta_k coupling: scale by ratio of absorbed constants exp(-2/sigma^2)
        theta_k = THETA_OLD * math.exp(-2.0 / sigma_0 ** 2) / math.exp(-2.0 / SIGMA_OLD ** 2)
        print(f"  {name:<14} {r_bar:>6.3f}  {kappa:>8.2f}  {sigma_0:>8.4f}  {theta_k:>8.4f}")

    print("  (use the smaller sigma_0 across classes as a conservative starting point)")
    print("  (theta_k hint assumes baseline sigma_0=0.5, theta_k=0.10 at D=512)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="snli_embeddings.bin")
    parser.add_argument("--n", type=int, default=1000,
                        help="number of valid pairs to collect")
    parser.add_argument("--batch", type=int, default=64,
                        help="CLIP inference batch size")
    parser.add_argument("--pca", type=int, default=None, metavar="D",
                        help="project embeddings to D dims via joint PCA + re-normalise")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast
    import torch

    print("Loading CLIP ViT-B/32 text encoder …")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(device)
    tokenizer = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    print(f"Streaming SNLI (first {args.n} valid pairs) …")
    ds = load_dataset("stanfordnlp/snli", split="train", streaming=True)

    records: list[tuple[str, str, int]] = []  # (premise, hypothesis, class)
    for item in ds:
        if len(records) >= args.n:
            break
        label = item.get("label", -1)
        cls = LABEL_MAP.get(label)
        if cls is None:
            continue
        premise    = item["premise"].strip()
        hypothesis = item["hypothesis"].strip()
        if not premise or not hypothesis:
            continue
        records.append((premise, hypothesis, cls))

    n = len(records)
    print(f"  {n} pairs collected, embedding …")

    premise_embs = np.zeros((n, DIM), dtype=np.float32)
    hyp_embs     = np.zeros((n, DIM), dtype=np.float32)
    labels       = np.zeros(n, dtype=np.uint32)

    def encode(texts: list[str]) -> np.ndarray:
        inputs = tokenizer(texts, return_tensors="pt", padding=True,
                           truncation=True, max_length=77).to(device)
        with torch.no_grad():
            emb = model(**inputs).text_embeds.cpu().numpy().astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        return emb

    batch = args.batch
    for start in range(0, n, batch):
        end = min(start + batch, n)
        chunk = records[start:end]
        premise_embs[start:end] = encode([r[0] for r in chunk])
        hyp_embs[start:end]     = encode([r[1] for r in chunk])
        for i, (_, _, cls) in enumerate(chunk):
            labels[start + i] = cls
        if start % (batch * 10) == 0:
            print(f"  {end}/{n} …")

    if args.pca is not None:
        from sklearn.decomposition import PCA
        d_target = args.pca
        print(f"\nPCA projection D={DIM} → D={d_target} (joint fit) …")
        joint = np.concatenate([premise_embs, hyp_embs], axis=0)  # (2n, 512)
        pca = PCA(n_components=d_target)
        pca.fit(joint)
        premise_embs = pca.transform(premise_embs).astype(np.float32)
        hyp_embs     = pca.transform(hyp_embs).astype(np.float32)
        # re-normalise — mandatory to restore spherical geometry
        premise_embs /= np.linalg.norm(premise_embs, axis=1, keepdims=True) + 1e-8
        hyp_embs     /= np.linalg.norm(hyp_embs,     axis=1, keepdims=True) + 1e-8
        out_dim = d_target
        _print_vmf_hints(premise_embs, hyp_embs, labels, d_target)
    else:
        out_dim = DIM

    out = Path(args.out)
    with out.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<QQ", n, out_dim))
        f.write(premise_embs.tobytes())
        f.write(hyp_embs.tobytes())
        f.write(labels.tobytes())

    size_mb = out.stat().st_size / 1_048_576
    n_cls = len(set(labels.tolist()))
    print(f"\nWrote {out}: {n} pairs  dim={out_dim}  {n_cls} classes  {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
