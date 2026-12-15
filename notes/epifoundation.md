---
node: EpiFoundation
status: done
filled: 2026-12-14
---

# EpiFoundation

> EpiFoundation learns scATAC-seq cell embeddings by feeding a Transformer only the cell's non-zero peaks, and pretrains it with cross-modal supervision: from the peak set, predict which genes are expressed in the same cell (peak-to-gene alignment) on paired 10x Multiome data.

| At a glance | |
|---|---|
| Architecture | Transformer encoder (6 FlashAttention-2 blocks, 512-d), [CLS] cell embedding, batch embedding concatenated during pretraining, MLP decoder over gene embeddings |
| Input | Set of accessible peaks in a binarised peak × cell matrix (peak ID embedding + chromosome embedding), up to 12,000 peaks per cell |
| Objective | Binary prediction of gene expression for 8,000 sampled genes per cell, balanced between expressed and unexpressed |
| Parameters | not reported |
| Training data | MiniAtlas: 100,000+ 10x Multiome cells (paired ATAC + RNA), 19 tissues, 56 cell types, one jointly called peak set |

## 1. Problem and motivation

scATAC-seq has 10^5–10^6 peaks per dataset and is extremely sparse (at most two DNA copies per locus in a diploid cell). Encoding all peaks is too expensive, and learning peak-to-peak correlations by masking from such sparse, binary data is hard. Most scATAC methods are task-specific (SCALE, SCATE, AtacWorks, BAVARIA, MultiVI). GET works at pseudobulk level and gives up single-cell resolution. The authors wanted a single-cell ATAC foundation model whose cell embeddings support annotation, batch correction and expression prediction.

## 2. Core idea

- **Only non-zero peaks.** The authors argue that knowing *which* peaks are open is enough to represent a cell. Dropping zeros makes the sequence short and dense in information. With a maximum length of 12,000, more than 95% of cells keep all their accessible peaks.
- **Gene expression as the pretraining target instead of masked peaks.** Rather than reconstruct sparse peaks, the model predicts the paired binary RNA profile of the same cell. Expression is denser and closer to phenotype, so the cell embedding is pushed to encode the parts of chromatin state that matter for transcription. This is a cross-modal "peak-to-gene alignment".

## 3. Method

### 3.1 Overview

```text
10x Multiome sample ──Cell Ranger ARC──> fragments + RNA counts
   pooled MACS2 peak calling ──Signac──> peak × cell, binarised (A)
   RNA ──normalise, log──> binarised expression (B_binary)

cell i: non-zero peaks P_i+ (≤12,000, random subsample if more)
   Z_i = PeakEmb(P_i+) + ChrEmb(chr(P_i+))     [CLS] prepended
        │
   6 × Transformer block (FlashAttention-2)
        │
   z_c = [CLS]  ──concat── batch embedding z_b   (pretraining only)
        │
   broadcast, concat with GeneEmb(g) for 8,000 sampled genes
        │
   decoder D_pre ──> P(gene expressed)   (balanced 0/1 genes)

fine-tuning: z_c → cell type (cross-entropy)
             z_c → 10 expression bins per gene (MSE on bin index)
```

### 3.2 Pretraining

- Each cell samples 8,000 genes, half expressed and half not, so the binary target is not dominated by zeros.
- The batch embedding is concatenated to the cell embedding only in pretraining, scGPT-style, so the [CLS] embedding itself can stay batch-free.
- 6 blocks, embedding dim 512, 140 epochs, batch size 8 with 20-step gradient accumulation.

### 3.3 Fine-tuning

- Annotation: a decoder from z_c to cell-type labels. The batch-correction evaluation uses embeddings from the annotation-fine-tuned model.
- Expression prediction: raw counts normalised and discretised into 10 levels, predicted from z_c with an MSE loss.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Cell type annotation | Fine-tune and test splits of Kidney, PBMC, BMMC, ALLTissue | ACC 0.914 / 0.884 / 0.762 / 0.842; macro F1 0.708 / 0.630 / 0.503 / 0.693. No baseline is reported for this task |
| Batch correction | 3 tissues; vs scANVI, Harmony, LIGER, peak PCA; scIB metrics (ISO, NMI, ASW, cLISI, GC, ASW_batch) | Best on the majority of metrics and datasets |
| Expression prediction | Protein-coding genes; vs Signac Gene Activity | Pearson 0.478 / 0.399 / 0.442 / 0.406 (PBMC / BMMC / Kidney / ALLTissue) vs 0.164 / 0.178 / 0.202 / 0.180 for Gene Activity. MSE also lower |
| Ablation | Kidney batch correction | Removing batch or chromosome embedding lowers NMI and ASW_batch |

The idea worth keeping is cross-modal pretraining: when paired data exist, supervising ATAC embeddings with expression is a cheap way to inject phenotype-relevant signal and avoids masked reconstruction on near-binary data. The evaluation is thin, though. Annotation has no baseline. Expression prediction is compared only with Gene Activity, a weak heuristic, and not with learned cross-modal models (BABEL and others). Batch correction uses embeddings from a model fine-tuned with cell-type labels, which gives it an advantage over unsupervised baselines such as Harmony or PCA.

## 5. Related work

- **[scGPT](scgpt.md)**: the source of the batch-embedding trick and of the general recipe of value bins and gene embeddings for the expression decoder.
- **[GET](get.md)**: cited as the main prior chromatin foundation model. EpiFoundation contrasts itself by keeping single-cell resolution.
- **[EpiAgent](epiagent.md)**: also keeps only accessible regions as tokens, but ranks them by TF-IDF on a fixed cCRE vocabulary and pretrains on ATAC alone. EpiFoundation uses an unordered set from one jointly called peak set and pretrains with paired RNA.
- **[ChromFound](chromfound.md)**: takes the opposite stance on zeros (keeps all OCRs, masks zeros and non-zeros alike) and avoids a vocabulary by using coordinates.

## 6. Limitations and open questions

- The peak vocabulary is the MACS2 peak set called on the MiniAtlas pool. Applying the model to a new dataset needs its fragments re-quantified on this peak set. The paper does not discuss peaks missing from the vocabulary.
- Pretraining needs paired multiome data, which caps the corpus at about 100k cells, small for a "foundation" model. Whether the approach scales to unpaired ATAC atlases is open.
- The input is binarised, so count information is thrown away. Peaks also carry no explicit genomic position beyond chromosome identity. Whether the Transformer can exploit neighbouring peaks is unclear.
- Zero-shot use is not evaluated. All downstream tasks fine-tune on splits of the same tissues used in pretraining.
- The ablation covers only one dataset (kidney) and one task. There is no ablation of the RNA-supervised objective against a masked-peak objective, the paper's central claim.
