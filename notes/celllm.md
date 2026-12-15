---
node: CellLM
status: done
filled: 2026-12-14
---

# CellLM

> A scBERT-style Performer cell encoder that adds a contrastive objective to fix the anisotropic embedding space of BERT-type models, made affordable at large batch sizes by "divide-and-conquer" contrastive learning, and pretrained on both normal (PanglaoDB) and cancer (CancerSCEM) cells.

| At a glance | |
|---|---|
| Architecture | Performer encoder over non-zero genes, with a [CLS] token |
| Input | Non-zero genes only; token = binned expression embedding (512-d) + PPI-derived gene embedding (GraphMAE on a protein-protein interaction network) |
| Objective | Masked expression-bin prediction + SimCSE-style contrastive loss (dropout as augmentation) + tumour-vs-normal [CLS] classification |
| Parameters | over 50M |
| Training data | ~1.76M cells (1,126,580 PanglaoDB cells from 74 tissues + 638,341 CancerSCEM cells from 208 cancer samples) |

## 1. Problem and motivation

Earlier single-cell language models ([scBERT](scbert.md), [Exceiver](exceiver.md)) relied solely on BERT-style masked reconstruction. In NLP, such models are known to produce anisotropic embedding spaces: frequent tokens cluster together while rare tokens scatter, which hurts similarity-based use of embeddings. The authors argue gene expression frequencies are similarly skewed, so the same degradation carries over to cell embeddings. Contrastive learning spreads embeddings more uniformly, but needs large batches for enough negatives, and with ~19,000-gene inputs and a large encoder, GPU memory caps the batch size. Memory banks and MoCo enlarge the negative pool but encode positives and negatives with different (or asynchronously updated) encoders. Separately, prior models were trained only on normal tissue, although cancer cells matter for drug-response applications.

## 2. Core idea

- **Divide-and-conquer contrastive learning.** Trade time for memory: first encode the whole large batch in chunks without gradients to get every embedding; then re-encode one mini-batch at a time with gradients, splice those embeddings into the full matrix, compute the full-batch contrastive loss, backpropagate, and accumulate gradients across mini-batches before one update. The appendix proves the accumulated gradient equals that of end-to-end contrastive learning, so negatives and positives always come from the same, synchronously updated encoder. This is essentially gradient caching applied to cell embeddings.
- **Feature-level augmentation.** Perturbing expression values could change their meaning, so positives are two forward passes of the same cell with different dropout masks (as in SimCSE); other cells in the batch are negatives.
- **Normal plus cancer cells.** Pretraining mixes healthy and tumour cells and adds a binary tumour-vs-normal prediction on the [CLS] token, intended to make cell-level representations sensitive to disease state.

## 3. Method

### 3.1 Overview

```text
counts → log(1 + n / Σn × 1e4) → keep non-zero genes only (cuts cost >70%)
   │
token_k = ExprEmb(bin(y_k))  +  GeneEmb(p_k)   ← GraphMAE on PPI network
   │  [CLS] prepended
   ▼
Performer encoder (linear attention)
   │
   ├─ masked positions → expression-bin classification (MLM, CE)
   ├─ cell embedding ×2 (dropout) → contrastive loss, divide-and-conquer
   └─ [CLS] → tumour vs. normal (BCE)
```

### 3.2 Divide-and-conquer contrastive learning

For a big batch of T cells: (1) compute all embeddings h and h+ chunk by chunk without saving gradients; (2) for mini-batch k, recompute its embeddings with gradients, substitute them into the cached matrix, compute the InfoNCE loss over the whole T × T similarity matrix, and backpropagate; (3) repeat for every mini-batch with gradient accumulation, then update. With a 40 GB A100 and contrastive batch size 256, the authors estimate end-to-end training would cap sequence length at about 50 genes, whereas their approach allows around 13,000.

### 3.3 Downstream adaptation

Cell type annotation (Zheng68K, Baron) and drug sensitivity prediction at two levels: single-cell binary sensitivity (GSE149383 lung cancer, GSE117872 oral squamous cancer, with full and 5% few-shot training) and cell-line IC50 regression on CCLE/GDSC with a simplified TGDRP drug encoder, under warm-start and cold-start (unseen cell lines) splits.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Cell type annotation | Zheng68K | Macro F1 71.8 vs. scBERT 68.8 and Scanpy 49.5; accuracy 81.0 vs. 77.9 |
| Cell type annotation | Baron (human, 13 types) | Macro F1 90.1 vs. scBERT 84.4; accuracy 98.2 vs. 97.2 |
| Contrastive ablation | Same two datasets | Without contrastive loss: macro F1 66.4 / 85.5; with MoCo instead: 67.0 / 89.0 |
| Single-cell drug sensitivity | Few-shot (5% training) | F1 88.7 vs. scBERT 73.8 (GSE149383); 89.0 vs. 87.4 (GSE117872) |
| Cell-line drug sensitivity | CCLE/GDSC IC50, warm / cold start | Pearson 0.934 / 0.885 vs. DeepCDR 0.863 / 0.847 and scBERT encoder 0.872 / 0.857 |
| Model size | 8M / 25M / 50M on Zheng68K | Macro F1 68.0 / 70.4 / 71.8 |
| Interpretability | Top-attention genes for tumour vs. normal | Clustering on top-20 attention genes gives ARI 0.203 vs. 0.065 for top-20 expressed genes; B2M, TMSB4X, ACTB rank highest |

The key lesson is that adding a properly synchronised contrastive objective to masked pretraining gives measurable gains on annotation and drug-response tasks, and the gradient-equivalence trick is a reusable engineering tool. Caution: the only foundation-model baseline is scBERT (reproduced by the authors), annotation is tested on two datasets, and the "no contrastive" ablation is the sole evidence that anisotropy was the problem; embedding isotropy itself is never measured.

## 5. Related work

- **[scBERT](scbert.md)**: CellLM keeps its Performer backbone, binned expression tokens and masked prediction, but drops zero genes, swaps gene2vec for PPI-graph embeddings, and adds contrastive and tumour/normal objectives.
- **[SimCSE](https://doi.org/10.18653/v1/2021.emnlp-main.552) / [MoCo](https://doi.org/10.1109/CVPR42600.2020.00975)**: CellLM borrows SimCSE's dropout positives; MoCo is the ablation baseline whose asynchronous encoders it argues against.
- **[Exceiver](exceiver.md)**: another BERT-style predecessor cited as sharing the anisotropy problem.
- **[xTrimoGene](xtrimogene.md)**: contemporaneous answer to the same cost problem of long sparse inputs, via an asymmetric encoder-decoder rather than dropping zeros and using Performer.

## 6. Limitations and open questions

- The authors list using scRNA-seq only and covering only normal and cancer cells as limitations.
- The claim that BERT-style single-cell models suffer from anisotropy is argued by analogy to NLP; no isotropy metric on cell or gene embeddings is reported.
- In the appendix, CellLM's warm-start Pearson is given as 0.912 (Table B.1), while the main text reports 0.934 for the same setting; the discrepancy is not explained.
- The number of expression bins, number of layers, masking ratio and contrastive batch details beyond 256 are deferred to appendices not covered here; the 50M parameter count is not broken down.
- Divide-and-conquer requires two forward passes per sample (one without gradients), so it trades substantial extra compute for memory; training time is not reported.
- The tumour-vs-normal [CLS] task gives a modest gain (Pearson +0.014 / +0.015 on cell-line drug response) and may bias the embedding toward that one axis.
