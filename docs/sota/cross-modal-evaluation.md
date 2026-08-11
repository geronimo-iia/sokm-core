# Cross-Modal Evaluation — CLIP, ALIGN and Retrieval Metrics

## Sources

**CLIP:** Radford et al. 2021 — "Learning Transferable Visual Models From Natural Language Supervision"  
arXiv: https://arxiv.org/abs/2103.00020  
Code: https://github.com/openai/CLIP

**ALIGN:** Jia et al. 2021 — "Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision"  
arXiv: https://arxiv.org/abs/2102.05918

**ImageBind:** Girdhar et al. 2023 — "ImageBind: One Embedding Space To Bind Them All"  
arXiv: https://arxiv.org/abs/2305.05665

**Cross-modal retrieval survey:** Wang et al. 2016 — "Comprehensive Survey on Cross-modal Retrieval"  
arXiv: https://arxiv.org/abs/1607.06215

---

## What these systems do

CLIP and ALIGN learn a shared embedding space for images and text by training on hundreds of millions of image-caption pairs with contrastive loss. At inference, an image embedding and a text embedding are close in the shared space if they describe the same concept.

These are **offline, supervised, large-scale** systems. They are not alternatives to sokm. The relevance is entirely in their **evaluation methodology**.

---

## Evaluation metrics that transfer to sokm

### Recall@K (R@K)

The standard cross-modal retrieval metric. Given a query from modality A, retrieve the top-K candidates from modality B. R@K = fraction of queries where the correct answer appears in the top K.

For sokm's `recall_from()` and `ModalNetwork::recall()`:

```
R@1  = fraction of queries where top-1 result is correct
R@5  = fraction of queries where correct result is in top 5
R@10 = fraction of queries where correct result is in top 10
```

This is directly applicable. sokm's `recall_from()` returns `Vec<(kernel_idx, score)>` sorted descending — R@K is the fraction of test queries where the ground-truth kernel appears in the first K entries.

### Median Rank (MedR)

The median rank of the correct answer across all queries. Lower is better. Robust to outliers — a few very bad retrievals don't dominate the metric.

### Mean Reciprocal Rank (MRR)

`MRR = mean(1/rank_of_correct_answer)`. Rewards systems that rank the correct answer highly even when it is not first.

### Cross-modal retrieval symmetry

CLIP reports both image→text and text→image retrieval. For sokm, this maps to `recall_from(src=0)` and `recall_from(src=1)`. A well-trained sokm should have similar R@K in both directions — asymmetry indicates the cross-edge store is directionally biased.

---

## Benchmark construction for sokm

CLIP uses zero-shot evaluation on standard datasets (ImageNet, MSCOCO). sokm needs a different approach since it is online and unsupervised:

**Training phase**: present N paired inputs `(x1_i, x2_i)` with class labels. Let sokm learn cross-modal associations.

**Test phase**: present only `x1_i` (modality 1 cue). Retrieve top-K from modality 2. Check if the retrieved kernel has the same class label as the query.

**Metrics**: R@1, R@5, MedR, MRR — same as CLIP.

**Baseline**: random retrieval gives R@K = K/N. sokm should significantly exceed this after sufficient training.

**Ablation**: compare with cross-edges disabled (pure intra-modal retrieval) to isolate the contribution of cross-modal binding.

This benchmark is missing from sokm's test suite. It belongs in `docs/improvements/test-coverage-gaps.md` as gap #7.

---

## What CLIP's architecture reveals about sokm's cross-modal design

CLIP uses a **shared embedding space** — both modalities are projected into the same vector space before comparison. sokm uses **directed bipartite edges** — modal1 kernels and modal2 kernels live in separate spaces, connected by learned weights.

The CLIP approach requires a projection layer (a neural network). sokm's approach requires only a scalar weight per kernel pair. sokm's approach is:
- More interpretable (each edge weight is a co-activation count)
- More memory-efficient (sparse edge store vs dense embedding matrix)
- Less expressive (cannot capture complex cross-modal transformations)
- Online (CLIP requires offline training)

For the agent use case (sokm-rs), sokm's approach is correct — the agent does not have access to a large paired dataset and must learn associations online from experience.

---

## ImageBind: N-modality binding

ImageBind (Meta 2023) extends CLIP to 6 modalities (image, text, audio, depth, thermal, IMU) by binding all modalities to image embeddings. The image acts as a "hub" modality — all other modalities are aligned to it.

For sokm's `ModalNetwork`: this suggests a **hub topology** as a useful default — one modality (e.g. semantic/language) acts as the hub, all others connect to it. This is simpler than a fully connected topology and may train faster with less data.

The hub topology in `ModalNetwork` terms:
```
connect(audio, semantic)
connect(visual, semantic)
connect(proprioceptive, semantic)
```
Rather than all-pairs connections. Worth documenting as a recommended topology pattern in `ModalNetworkBuilder` docs.

---

## Practical note on evaluation

sokm's retrieval quality degrades when:
1. Cross-edges have decayed below `min_weight` (too aggressive `xi`)
2. Kernels have gone extinct before the test query (too aggressive `p1_kernel`)
3. The training distribution shifts (new patterns push old kernels into extinction)

R@K measured over time (not just at end of training) reveals which of these is occurring. A declining R@K curve indicates extinction is too aggressive. A flat R@K curve that never improves indicates `delta` is too small or `require_class_match` is blocking valid associations.
