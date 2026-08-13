# Experiments

Reproducible experiments evaluating sokm-core on real-world data.

Each experiment is self-contained: one folder, one README, one data prep script, one Rust evaluation program.

## Index

| Experiment | Dataset | What it measures |
|------------|---------|-----------------|
| [coco-cross-modal](coco-cross-modal/) | MS-COCO (image + caption, 80 classes) | Cross-modal retrieval R@K, MedR, MRR at D=512 with CLIP embeddings |

## How experiments are structured

```
docs/experiments/<name>/
  README.md           — protocol, results, interpretation, how to reproduce
  prepare_<name>.py   — one-time data prep: download, embed, write .bin
  requirements.txt    — Python deps for the prep script
  eval_<name>.rs      — Rust evaluation program
  .gitignore          — excludes generated .bin files and model cache
```

The `.bin` files are not committed. Run the prep script once to generate them locally.
