#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "datasets>=2.14",
#   "transformers>=4.35",
#   "torch>=2.0",
#   "Pillow>=9.0",
#   "numpy>=1.24",
# ]
# ///
"""
Prepare MS-COCO cross-modal embeddings for eval_coco.rs.

Downloads MS-COCO validation split via HuggingFace datasets, computes CLIP
ViT-B/32 embeddings for images and captions, and writes coco_clip.bin.

Each image contributes one pair: image embedding + first caption embedding.
Class label = dominant COCO category id (0-indexed, 0..79).

Usage:
    uv run prepare_coco.py [--out coco_clip.bin] [--n 5000] [--batch 64]

Output binary format (little-endian):
    magic:            [u8; 8]  = b"SOKMCOCO"
    n_pairs:          u64
    dim:              u64      = 512
    image_embeddings: f32 × (n_pairs × dim)   L2-normalised
    text_embeddings:  f32 × (n_pairs × dim)   L2-normalised
    class_labels:     u32 × n_pairs           0-indexed COCO category (0..79)
"""
import argparse
import struct
from collections import Counter
from pathlib import Path

import numpy as np


MAGIC = b"SOKMCOCO"
DIM = 512  # CLIP ViT-B/32 output dimension

# COCO 80 category ids (stable, from the COCO spec) → 0-indexed class label.
# Sorted ascending; gaps in the original id space (e.g. no id 12) are intentional.
_COCO_IDS = [
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
    37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]
CAT_MAP: dict[int, int] = {cid: idx for idx, cid in enumerate(_COCO_IDS)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="coco_clip.bin")
    parser.add_argument("--n", type=int, default=5000,
                        help="max image-caption pairs to include")
    parser.add_argument("--batch", type=int, default=64,
                        help="CLIP inference batch size")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import CLIPModel, CLIPProcessor
    import torch

    print("Loading CLIP ViT-B/32 …")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    print(f"Streaming MS-COCO 2017 validation split (first {args.n} valid pairs) …")
    ds = load_dataset("detection-datasets/coco", split="val",
                      streaming=True, trust_remote_code=True)

    # Collect valid pairs — streaming: fetches only what is needed, no full download
    records: list[tuple] = []  # (image, caption_str, class_label)
    for item in ds:
        if len(records) >= args.n:
            break
        objs = item.get("objects", {})
        cats = objs.get("category", [])
        if not cats:
            continue
        dominant_cid = Counter(int(c) for c in cats).most_common(1)[0][0]
        cls = CAT_MAP.get(dominant_cid)
        if cls is None:
            continue
        caption = item.get("caption") or f"a photo of object {dominant_cid}"
        records.append((item["image"], caption, cls))

    n = len(records)
    print(f"  {n} pairs collected, embedding …")

    img_embs = np.zeros((n, DIM), dtype=np.float32)
    txt_embs = np.zeros((n, DIM), dtype=np.float32)
    labels   = np.zeros(n, dtype=np.uint32)

    batch = args.batch
    for start in range(0, n, batch):
        end = min(start + batch, n)
        chunk = records[start:end]
        images   = [r[0] for r in chunk]
        captions = [r[1] for r in chunk]

        with torch.no_grad():
            img_inputs = processor(images=images, return_tensors="pt",
                                   padding=True).to(device)
            txt_inputs = processor(text=captions, return_tensors="pt",
                                   padding=True, truncation=True,
                                   max_length=77).to(device)
            ie = model.get_image_features(**img_inputs).cpu().numpy().astype(np.float32)
            te = model.get_text_features(**txt_inputs).cpu().numpy().astype(np.float32)

        # L2 normalise
        ie /= np.linalg.norm(ie, axis=1, keepdims=True) + 1e-8
        te /= np.linalg.norm(te, axis=1, keepdims=True) + 1e-8

        img_embs[start:end] = ie
        txt_embs[start:end] = te
        for i, (_, _, cls) in enumerate(chunk):
            labels[start + i] = cls

        if (start // batch) % 10 == 0:
            print(f"  {end}/{n} …")

    out = Path(args.out)
    with out.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<QQ", n, DIM))
        f.write(img_embs.tobytes())
        f.write(txt_embs.tobytes())
        f.write(labels.tobytes())

    size_mb = out.stat().st_size / 1_048_576
    n_classes_present = len(set(labels.tolist()))
    print(f"\nWrote {out}: {n} pairs  dim={DIM}  {n_classes_present}/80 classes  {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
