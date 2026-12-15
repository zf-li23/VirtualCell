---
node: CellFM
status: done
filled: 2026-12-14
---

# CellFM

> An 800M-parameter, human-only single-cell foundation model trained on ~100 million cells, built on ERetNet (a RetNet variant with linear-complexity gated attention, a gated linear unit and DeepNorm) and pretrained by regressing masked expression values over up to 2,048 expressed genes per cell, with LoRA for fine-tuning.

| At a glance | |
|---|---|
| Architecture | 40 stacked ERetNet blocks, hidden 1,536, 48 heads (head dim 32); linear-complexity gated multi-head attention + SGLU + DeepNorm; LoRA adapters for fine-tuning |
| Input | Up to 2,048 expressed genes per cell (randomly chosen among highly expressed if more); token = MLP-projected expression value + gene ID embedding (24,079-gene vocabulary); plus a [CLS] token |
| Objective | Masked expression regression (MSE on 20% of non-padded genes) from gene outputs, plus a second MSE predicting masked values from the [CLS] feature via inner products with gene embeddings |
| Parameters | 800M |
| Training data | 102,304,686 human cells from 19,914 samples; trained on 32 Ascend910 NPUs with MindSpore |

## 1. Problem and motivation

Single-cell foundation models fall into three groups by how they treat expression: ordering (rank-based, e.g. [tGPT](tgpt.md), [Geneformer](geneformer.md)), value categorisation (binned, e.g. [scBERT](scbert.md), [scGPT](scgpt.md), [UCE](uce.md)), and value projection (continuous values projected into embeddings, e.g. [scFoundation](scfoundation.md), [GeneCompass](genecompass.md)). Human-only models had been trained on around 50 million cells with at most ~100M parameters, mainly because collecting heterogeneous public data in many formats is laborious. The authors set out to double the human corpus and scale parameters about eightfold, which requires an architecture cheaper than standard attention.

## 2. Core idea

- **Data first.** FASTQ files, matrices and Seurat/Scanpy objects from GEO, ENA, GSA, ImmPort and others were reprocessed through a standardised pipeline (Singleron's SynEcoSys database) into ~102M human cells, about twice the human data of previous models.
- **A linear-attention backbone to afford 800M parameters.** RetNet's retention, reformulated to compute K and V first and then Q, gives linear complexity in the number of genes. The authors replace RetNet's feed-forward network with a simple gated linear unit (SGLU) and its pre-LayerNorm with DeepNorm post-normalisation for stability at depth.
- **Value projection.** Expression values are mapped to embeddings with a small MLP (no binning), added to a gene-ID embedding, and the model regresses masked values, keeping the data's full resolution.

## 3. Method

### 3.1 Overview

```text
cell: expressed genes; keep ≤ 2,048 (pad if fewer)
   │ log1p-normalised value → MLP (with learnable residual) → value emb
   │ 20% of non-padded genes: value emb replaced by learnable mask vector
   │ + gene ID embedding (24,079 × 1,536);  append [CLS]
   ▼
40 × ERetNet block:
   gated multi-head retention (linear in genes, swish gate, GroupNorm)
   → SGLU → DeepNorm
   │
   ├─ gene outputs → MLP → masked expression (MSE)
   └─ [CLS] → W_cls, sigmoid → inner product with gene embeddings
                → masked expression (second MSE)
fine-tuning: LoRA on ERetNet weights (LayerNorm also trainable)
```

### 3.2 Pretraining

Adam with starting learning rate 1e-7, 2 epochs, total batch size 128 across 4 servers with 8 Ascend910 NPUs each. On an 80M-parameter version, loss dropped from about 8 to below 1 during the first epoch and changed little in the second, which motivated the 2-epoch schedule. The corpus spans normal donors (46.3M cells) and diseases (e.g. 7.1M from viral infections, 3.5M from lung cancer), mostly 10x Genomics (66.7M cells), and includes lncRNAs.

### 3.3 Model sizes in practice

Based on a scaling study in the supplement, the 80M-parameter CellFM is the one used for cell annotation and batch integration. The 800M model performed poorly in the zero-shot (frozen embedding) annotation setting but best when fine-tuned.

### 3.4 Ablations

On the 80M model and cell annotation, removing SGLU or DeepNorm cost 0.8% and 0.9%, removing the [CLS] loss 0.4%, and a classic Transformer backbone was 1.2% worse. LoRA left annotation accuracy almost unchanged while shortening fine-tuning.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Gene function (binary, zero-shot) | Dosage sensitivity, bivalent vs. non-methylated, bivalent vs. Lys4-only | Best on all three; average accuracy 5.68% and 5.86% above UCE and scGPT |
| Gene function (GO) | Top-10 terms in BP, CC, MF | Average AUPR 1.6% above GeneCompass and 1.94% above UCE |
| Perturbation | GEARS with CellFM gene embeddings, Adamson and Norman | Average PCC +1% and MSE 1.45% better than scFoundation; +4.75% PCC and 7% MSE vs. GEARS |
| Reverse perturbation | Norman subset of 20 genes, scGPT protocol | 81.8% of correct perturbations within top-10 predictions, 18.1% higher than scGPT |
| Drug perturbation | CellOT with CellFM cell representations, four drugs | Improvements of 66.6% in average l2 and 2.2% in PCC over CellOT |
| Cell annotation, frozen (80M) | 8 intra-dataset and 7 cross-batch datasets (scEval framework) | Average intra-dataset accuracy 92.91%, 2.02% above scFoundation; cross-batch 2.3% above scFoundation |
| Cell annotation, fine-tuned (800M) | Cross-batch datasets | Accuracy 12.8% above scGPT and 15.92% above Geneformer; GeneCompass comparable |
| Gene networks | KEGG enrichment of embedding-derived gene programs | More enriched pathways than a co-expression network at most resolutions |

The key point is scale: CellFM is the largest human-only model in this lineage and shows gains across gene-level, perturbation and annotation tasks. But the improvements over scFoundation and GeneCompass are mostly 1–2 points, the best-performing size depends on the evaluation mode (80M frozen vs. 800M fine-tuned), and many percentages are given as relative improvements without the underlying absolute values in the main text.

## 5. Related work

- **[scFoundation](scfoundation.md)**: the main comparator in the same "value projection" family; CellFM keeps continuous-value regression but uses a top-2,048 expressed-gene context and a linear-attention backbone instead of the sparse encoder / Performer decoder, at 8× the parameters.
- **[GeneCompass](genecompass.md)**: another value-projection model at ~100M parameters; CellFM drops prior knowledge and mouse data in favour of twice as many human cells.
- **[AIDO.Cell](aido-cell.md)**: a contrasting route to scale, using dense full attention over all 19,264 genes rather than linear attention over 2,048; it reports diminishing returns beyond 100M, consonant with CellFM's 80M model being preferred for frozen embeddings.
- **[UCE](uce.md)** and **[scGPT](scgpt.md)**: value-categorisation baselines that CellFM outperforms on gene function and perturbation tasks.

## 6. Limitations and open questions

- The authors list limited interpretability of attention for static or global knowledge, absence of multi-species data, and no use of prior biological knowledge.
- Truncating to 2,048 expressed genes (random among highly expressed) means the "full transcriptome" is not modelled, and the random selection introduces input variability that is not analysed.
- That the 800M model underperforms in zero-shot annotation while the 80M model is used for most cell-level results raises questions about what the extra parameters buy; the scaling study is only in the supplement.
- The learning rate of 1e-7 and batch size of 128 for an 800M model are unusual; the training budget and compute time are not stated in the main text.
- The secondary [CLS] loss, which predicts masked values by inner products between a cell feature and gene embeddings, gives only a 0.4% gain and its role is not deeply analysed.
