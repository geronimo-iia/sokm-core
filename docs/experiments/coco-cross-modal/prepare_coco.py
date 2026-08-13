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
import sys
from pathlib import Path

import numpy as np


MAGIC = b"SOKMCOCO"
DIM = 512  # CLIP ViT-B/32 output dimension

# MS-COCO 80 category ids (1-indexed in COCO) → 0-indexed class label
COCO_CAT_TO_CLASS: dict[int, int] = {}


def _build_category_map(categories: list[dict]) -> dict[int, int]:
    """Map COCO category_id → 0-indexed class label (sorted by id)."""
    ids = sorted(c["id"] for c in categories)
    return {cid: idx for idx, cid in enumerate(ids)}


def _dominant_class(annotations: list[dict], cat_map: dict[int, int]) -> int | None:
    """Return the 0-indexed class of the most frequent category in annotations."""
    if not annotations:
        return None
    counts: dict[int, int] = {}
    for ann in annotations:
        cid = ann["category_id"]
        counts[cid] = counts.get(cid, 0) + 1
    dominant = max(counts, key=lambda k: counts[k])
    return cat_map.get(dominant)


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

    print("Loading MS-COCO 2017 validation split …")
    ds = load_dataset("detection-datasets/coco", split="val", trust_remote_code=True)

    # Build category map from first item that has categories metadata
    cat_map: dict[int, int] = {}
    for item in ds:
        if item.get("objects") and item["objects"].get("category"):
            # HuggingFace COCO schema: objects.category is a list of 0-indexed ints
            # already mapped — use directly
            break

    # Fallback: build from raw category ids present in the split
    all_cat_ids: set[int] = set()
    for item in ds:
        objs = item.get("objects", {})
        for cid in objs.get("category", []):
            all_cat_ids.add(int(cid))
    cat_map = {cid: idx for idx, cid in enumerate(sorted(all_cat_ids))}
    n_classes = len(cat_map)
    print(f"  {n_classes} categories found")

    print(f"Loading CLIP ViT-B/32 …")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    # Collect valid pairs (image, caption, class_label)
    records: list[tuple] = []  # (image, caption_str, class_label)
    for item in ds:
        if len(records) >= args.n:
            break
        objs = item.get("objects", {})
        cats = objs.get("category", [])
        if not cats:
            continue
        # dominant category
        from collections import Counter
        dominant_cid = Counter(int(c) for c in cats).most_common(1)[0][0]
        cls = cat_map.get(dominant_cid)
        if cls is None:
            continue
        caption = item.get("caption") or ""
        if not caption:
            # use category name as fallback caption if no caption field
            caption = f"a photo of a {dominant_cid}"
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
    print(f"\nWrote {out}: {n} pairs  dim={DIM}  {n_classes} classes  {size_mb:.1f} MB")
    print(f"Class distribution: {len(set(labels.tolist()))} distinct classes present")


if __name__ == "__main__":
    main()
