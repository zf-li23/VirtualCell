---
node: xTrimoGene
status: done
filled: 2026-12-14
---

# xTrimoGene

> Makes full-gene masked pretraining on scRNA-seq affordable with an MAE-style asymmetric encoder-decoder: a full-attention encoder sees only the unmasked non-zero genes (under 10% of the sequence), a light Performer decoder reconstructs all ~19,000 genes, and continuous expression is embedded with a learnable auto-discretisation instead of integer bins.

| At a glance | |
|---|---|
| Architecture | Asymmetric encoder-decoder: vanilla Transformer encoder on non-zero tokens, smaller Performer decoder over the full gene length |
| Input | 19,264 genes; token = auto-discretised expression embedding + learned gene embedding |
| Objective | Regression of masked expression values (MSE), masking both zero and non-zero positions |
| Parameters | 3M, 10M, 100M |
| Training data | About 5 million human cells from GEO (~50 billion effective gene tokens) |

## 1. Problem and motivation

Public human scRNA-seq data already exceeded 50 million cells, each with ~20,000 genes, but classic Transformers are prohibitive at that sequence length. The first single-cell pretrained model, [scBERT](scbert.md), showed the promise of pretraining but had two problems the authors call out explicitly:

- **Scalability.** About 90% of entries are zero, so most attention is spent between zero tokens. Training an 8.9M-parameter scBERT on 5 million cells for 5 epochs costs about 2.65 × 10^19 FLOPs, roughly 20 A100-days.
- **Coarse expression resolution.** Rounding to integers maps 1.99 and 2.01 to different embeddings but 1.01 and 1.99 to the same one, biasing training.

The goal was a pretraining framework that exploits sparsity to scale up model size and data, and represents continuous values faithfully.

## 2. Core idea

- **Encode only what carries information.** Non-zero expression holds most of a cell's information. The encoder therefore processes only unmasked non-zero genes (padded to the longest in the batch), which shortens the sequence to about a tenth and allows exact full attention. Zero-valued and masked positions are added back only for the decoder, which is shallower and uses Performer to handle the full 19,264 length. This mirrors MAE in vision, but with a biased masking scheme suited to sparse data.
- **Learnable discretisation of values.** A scalar expression value passes through a small network that produces softmax weights over 100 learnable bin embeddings; the token is their weighted sum. Close values get similar mixtures, distant values distinguishable ones.
- **Regression, with zeros supervised too.** The pretext task predicts the actual normalised value of masked positions (MSE) rather than a class. Both zero and non-zero positions are masked in roughly equal numbers, so the model cannot win by predicting zeros everywhere, yet still learns that some zeros are real low expression.

## 3. Method

### 3.1 Overview

```text
normalised expression vector (19,264 genes)
   │ (1) mask ~equal numbers of zero and non-zero positions
   │ (2) drop masked + zero positions   (3) pad to batch max length
   ▼
token = AutoBin(value) + GeneEmb(gene)
   ▼
Encoder: full-attention Transformer on unmasked non-zero genes (<10% of length)
   ▼
concat encoder outputs + [zero emb] + [mask emb] (+ gene embeddings) → linear
   ▼
Decoder: Performer over all 19,264 positions (fewer layers / heads / dims)
   ▼
shared linear head → predicted value; MSE on masked positions
```

### 3.2 Auto-discretisation

For value v: linear layer, leaky ReLU, a cross-layer projection with a mixing factor, softmax over 100 bins, then a weighted sum over a learnable look-up table. On a cell clustering benchmark, this beat three hand-crafted alternatives (rounding with zero, ceiling bins with a separate zero, equal-frequency bins).

### 3.3 Masking and training

Masking ratio was swept from 15% to 90% (with a higher ratio for non-zero than zero positions); clustering metrics peaked around 30%, which the authors interpret as expression vectors being more redundant than sentences. Regression outperformed a classification formulation on clustering. Model configurations: 3M (encoder 4 layers, 128-d; decoder 2 layers), 10M (encoder 4 layers, 256-d), 100M (encoder 12 layers, 12 heads, 768-d; decoder 6 layers, 8 heads, 512-d), giving the 2:1 encoder-to-decoder depth ratio. Data: about 5 million human cells collected from GEO, mapped to a 19,264-gene list, filtered to cells with more than 200 expressed genes, normalised to 10,000 counts and log-transformed. The 100M model trained for 5 epochs on 64 A100 80 GB GPUs, about 12 hours per epoch.

### 3.4 Downstream use

Cell type annotation fine-tunes the model with max pooling over gene embeddings and a linear classifier. For perturbation and drug synergy prediction, xTrimoGene's context embeddings replace raw expression input in existing frameworks (GEARS and DeepDDS respectively).

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Compute efficiency | ~10M-parameter models, 5M cells × 5 epochs | Total training FLOPs: Transformer 2.46 × 10^20, Performer (scBERT) 2.65 × 10^19, xTrimoGene 8.38 × 10^18 (3.4% of Transformer, ~3× cheaper than Performer) |
| Scaling | 3M, 10M, 100M models, data sizes 0.5M–5M | Loss improves consistently with model size across data sizes |
| Masked value recovery | Test cells grouped by cell type and sparsity | Pearson correlation stays above 0.8 even at 96% sparsity; higher than encoder-only Performer in most groups |
| Cell type annotation | Zheng68K / Segerstolpe, 100M model | Zheng68K: precision 0.7335, F1 0.7354 (scBERT 0.7029 / 0.6695; CellTypist 0.7454 / 0.7151). Segerstolpe: precision 0.8112, F1 0.8140 (CellTypist 0.7923 / 0.8117) |
| Perturbation prediction | GEARS on Norman et al. with xTrimoGene embeddings | 14.8% lower MSE on top-20 DE genes across all perturbation scenarios; also better than scBERT embeddings |
| Drug synergy | DeepDDS with xTrimoGene embeddings of bulk expression | Best ROC among DeepDDS, DeepSynergy, random forest |

The lasting contribution is architectural: sparsity-aware asymmetric encoding plus auto-discretisation became the backbone of [scFoundation](scfoundation.md), which scaled it further. Note that on Zheng68K, CellTypist actually has slightly higher precision than xTrimoGene, so "surpassing all methods" holds mainly for F1; annotation is tested on only two datasets, and the perturbation and drug results swap embeddings into existing models rather than evaluating xTrimoGene end to end.

## 5. Related work

- **[scBERT](scbert.md)**: the direct point of contrast. xTrimoGene keeps its masked reconstruction over all genes but replaces Performer-on-everything with sparse encoding, and integer bins with auto-discretisation.
- **[MAE](https://doi.org/10.1109/CVPR52688.2022.01553)**: inspiration for the asymmetric encoder-decoder; xTrimoGene adds biased zero/non-zero masking because sparsity, unlike image patches, makes zeros dominate.
- **[Exceiver](exceiver.md)**: earlier model that also excluded zero-expressed genes from attention and regressed masked values, using Perceiver IO instead of an asymmetric Transformer.
- **[scFoundation](scfoundation.md)**: the same team's successor, which reuses this architecture (code merged into its repository) and scales to ~100M parameters with read-depth-aware pretraining on ~50M cells.

## 6. Limitations and open questions

- The authors note pretraining uses expression values only, ignoring metadata such as condition, tissue and platform.
- Inference for the 100M model needs about 50 GB of memory for a cell with ~2,000 non-zero genes, beyond many academic GPUs.
- Pretraining data (~5M cells) is much smaller than the 50M+ cells the introduction motivates; the scaling study covers only up to 100M parameters and 5M cells.
- Evaluation of embeddings relies heavily on a cell clustering task whose dataset is described only in the appendix; ablations (masking ratio, discretisation) are measured on this single proxy.
- The commercial "xTrimoGene" and the academic "xTrimoGeneα" are distinguished in the paper; which weights correspond to the public service is not detailed.
