---
node: Tabula
status: done
filled: 2026-12-14
---

# Tabula

> Treats scRNA-seq as a table rather than a sentence. A transformer is pretrained with column-wise gene reconstruction and row-wise cell contrastive learning on realistically corrupted views, and training is federated across tissue "clients" so raw data never leave their owners.

| At a glance | |
|---|---|
| Architecture | Shared tabular transformer plus client-specific (per-tissue) embedders; [CLS] token as the cell embedding |
| Input | 1,200 HVGs per study, zeros included (23,156 gene columns overall); gene-name token + scGPT-style binned value, no gene order |
| Objective | MSE reconstruction of the original binned values from a corrupted view (60% of entries resampled from the in-batch marginal) + SimCLR contrastive loss between original and corrupted views (weight α = 0.03) |
| Parameters | not reported (not given in the main text) |
| Training data | 15M cells across 8 tissue clients (intestine, pancreas, lung, heart, blood, kidney, brain, others) |

## 1. Problem and motivation

Geneformer, scGPT and scFoundation borrow NLP objectives and turn a cell into a gene sequence, by rank order or by an attention-masking scheme. The authors point to three problems with this:

1. **Training–inference mismatch.** Masking with sentinel values such as −1 creates inputs never seen at inference.
2. **Ignoring the tabular structure.** A cell is an unordered row of mixed-type features (gene ID plus value), and gene-level and cell-level structure are two different axes of the same matrix.
3. **Privacy.** scRNA-seq data are vulnerable to linkage attacks, yet every existing foundation model pools all data centrally.

## 2. Core idea

Borrow from self-supervised tabular learning (XTab-style) and apply it to the cell-by-gene matrix.

- **Realistic corruption.** For each cell, 60% of gene values are replaced by values drawn from the same gene's empirical distribution within the batch. The corrupted cell still looks like a plausible cell, so there is no mask token to mismatch at inference.
- **Dual-axis objective.** *Column-wise*: reconstruct each gene's original binned values across the batch from the corrupted view (MSE), so the model learns gene distributions and gene–gene dependencies. *Row-wise*: treat a cell's original and corrupted views as a positive pair against all other cells in the batch (SimCLR), so the [CLS] embedding captures cell identity robustly to noise.
- **Federated pretraining.** Each tissue client keeps its own embedder for tissue-specific token and value embeddings and a local copy of the shared transformer. Only transformer weights travel to a server, are aggregated, and are broadcast back. The tissue split stands in for a multi-institution setting.

## 3. Method

### 3.1 Overview

```text
client k (tissue) data ── 1,200 HVGs, bin values (zeros kept) ──┐
                                                                 ├─ original view  c
                     resample 60% entries from batch marginals ─┴─ corrupted view c̃
                                     │
                  client-k embedder: gene token emb + value emb, + [CLS]
                                     │
                     shared tabular transformer (local copy)
                       ├─ gene columns → reconstruct original values (MSE)
                       └─ [CLS] of c and c̃ → SimCLR contrastive loss
                                     │
          upload transformer weights → server aggregates → broadcast (repeat rounds)

fine-tune: load client embedder + global transformer + task head (imputation, perturbation,
           annotation, multi-omics / batch integration)
```

### 3.2 Input representation

Each study contributes its own 1,200 HVGs, including zero-expressed ones, which the authors argue carry signal and which scGPT drops. Values use scGPT's per-cell binning. Genes are a set with no positional order. Metadata tokens (tissue, platform) are mentioned as a possible future extension, not used.

### 3.3 Fine-tuning

The tissue-specific embedder and the global transformer are loaded, then a task head is attached: a decoder for imputation of masked nonzero values, scGPT/GEARS-style perturbation prediction including reverse perturbation, a cross-entropy classifier for annotation, and integration heads. Federated-learning details (aggregation rule, number of rounds) and architecture size are in appendices that are not part of the text I read.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Pilot: objective × training regime | 1M CELLxGENE cells over 4 tissues; centralized vs federated, tabular vs MLM (15% mask); hPancreas annotation, Adamson / Norman perturbation | Tabular beat MLM in both regimes; federated-tabular was best overall |
| Data scaling | 0.3M → 3M → 15M pretraining cells, hPancreas annotation | Accuracy, precision, recall and macro F1 all rise with data |
| Gene imputation | PBMC5K, Jurkat, Melanoma, hPancreas; against scGPT, scBERT and Geneformer | Lower cell-level and gene-level MSE on all four (Wilcoxon P < 0.05) |
| Perturbation | Adamson / Norman / Replogle, Pearson-delta; against GEARS, CPA, linear regression, scGPT, Geneformer and scFoundation | Adamson: 0.695 all genes (best), DE 0.787 vs 0.789 for scGPT; Norman: best DE (0.778); Replogle: +0.069 (all) and +0.012 (DE) over scGPT |
| Reverse perturbation | 20-gene space, 210 combinations, scGPT setup | Top-1 hit rate 48.57% (2/2 correct) and 94.29% (1/2), well above scGPT |
| Cell type annotation | hPancreas, Myeloid, Cell Lines; fine-tuned against scGPT, Geneformer and scFoundation | Best on hPancreas and Cell Lines; on Myeloid slightly behind scFoundation in accuracy, ahead on the other metrics |

The interesting claim is that federated training costs nothing. In the 1M-cell pilot it even beat centralized training, and the tabular objective beat MLM under matched conditions. That pilot is small, though (4 tissues, 3 downstream datasets). The headline "half the pretraining data" compares 15M cells with scGPT's 33M under different objectives, so it is not a controlled data-efficiency test. All comparisons are fine-tuned, and zero-shot cell embeddings are not evaluated in the main text.

## 5. Related work

- **[scGPT](scgpt.md)**: Tabula reuses its value binning and much of its downstream protocol (perturbation, reverse perturbation, annotation datasets), but replaces generative masked modelling with tabular reconstruction plus contrastive learning, and keeps zero-valued HVGs.
- **[Geneformer](geneformer.md)** / **[scFoundation](scfoundation.md)**: the "sequence" models whose rank ordering or sentinel masking Tabula argues against.
- **[CellPLM](cellplm.md)**: another model that departs from per-gene token sequences; it treats cells as tokens and models cell–cell relations, while Tabula keeps genes as tokens but drops their order.
- **[Scimilarity](scimilarity.md)**: a contrast on the cell-level objective. Scimilarity shapes the cell space with label-based triplets, while Tabula's contrastive term is fully self-supervised and its positives are augmented views of the same cell.

## 6. Limitations and open questions

- The appendices (data, federated algorithm, pretraining configuration, ablations, integration results) are not in the text I read, so the aggregation scheme, communication rounds, model size and compute remain unverified here.
- Federated "clients" are tissues from public data, not real institutions with non-shareable data, so privacy benefits and robustness to truly heterogeneous clients are simulated. No formal privacy guarantee (for example differential privacy) is claimed, and weight sharing can itself leak information.
- Client-specific embedders mean a new tissue or institution needs either an existing embedder or new training. How to embed cells from an unseen tissue is not discussed in the main text.
- Per-study HVG selection makes the gene set dataset-dependent. Rare-but-important genes outside each study's 1,200 HVGs are never modelled.
- No zero-shot evaluation of cell embeddings is reported in the main text, which makes direct comparison with retrieval-oriented models difficult.
