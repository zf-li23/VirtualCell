---
node: AIDO.Cell
status: done
filled: 2026-12-14
---

# AIDO.Cell

> Takes scFoundation's data and read-depth-aware objective but replaces the sparse encoder / Performer decoder with a plain dense Transformer encoder that attends over all 19,264 genes at once (made feasible by FlashAttention-2), and trains models from 3M to 650M parameters to study how single-cell masked regression scales.

| At a glance | |
|---|---|
| Architecture | Bidirectional dense Transformer encoder (BERT-style) with LayerNorm and SwiGLU, no dropout; 3M / 10M / 100M / 650M (650M: 32 layers, hidden 1,280, 20 heads) |
| Input | Full transcriptome, 19,264 genes, no truncation; xTrimoGene auto-discretised value embeddings; plus source (S) and target (T) total-count tokens |
| Objective | Read-depth-aware masked expression regression (MSE), masking 30% of non-zero and 3% of zero values |
| Parameters | 3M, 10M, 20M, 30M, 50M, 100M, 650M (scaling series; only 100M evaluated downstream) |
| Training data | ~50 million human cells from 100+ tissues (963 billion gene tokens), scFoundation's curated list |

## 1. Problem and motivation

Benchmarks were showing that linear models often match or beat single-cell foundation models. The authors revisit why, and propose two likely causes:

- **Scale.** In NLP, language models only overtook supervised models after scaling to billions of parameters, while single-cell models had stayed around 100M or less.
- **Truncated context.** Most models drop or subsample genes to fit short contexts, so masked modelling learns an incomplete conditional distribution and misses information carried by repressed genes. Models that keep all genes (scBERT, scFoundation) rely on approximate attention such as Performer, which is reported not to follow Transformer scaling laws, and subquadratic alternatives impose inductive biases such as causality or sequential order that do not fit an unordered gene set.

AIDO.Cell is intended as the transcriptomics module of a larger "AI-driven Digital Organism", and its explicit aim is to test whether dense attention over the whole transcriptome, at scale, gives better representations.

## 2. Core idea

- **Dense attention over every gene.** No sparse encoding, no kernel approximation: each cell is a 19,264-token sequence with full self-attention. FlashAttention-2 (tiled computation in SRAM, making memory linear in sequence length) and bf16 make this trainable; the compute remains quadratic, a one-time cost that the authors expect to amortise through direct use or LoRA fine-tuning.
- **Keep what worked for value modelling.** Expression values stay continuous via xTrimoGene's auto-discretisation, and the read-depth-aware (RDA) objective from scFoundation makes the model robust to sequencing depth.
- **Batch by cells, not tokens.** Each batch holds 1,024 full transcriptomes; with 10–20% non-zero genes this corresponds to roughly 2–4 million non-zero gene tokens, comparable to typical MLM batch sizes.

## 3. Method

### 3.1 Overview

```text
raw profile X_raw (19,264 genes)
   │ with prob. 0.5: beta-binomial downsampling, b ~ Beta(2,2)  → X
   │ else X = X_raw
   │ S = log total counts of X,  T = log total counts of X_raw
   ▼
X → auto-discretised value embeddings (+ gene identity), append S, T
   │ mask 30% of non-zero and 3% of zero positions
   ▼
dense Transformer encoder, full attention over all 19,266 tokens
(FlashAttention-2, bf16, SwiGLU, LayerNorm)
   │
   ▼
predict X_raw at masked positions (MSE)
```

### 3.2 Training

All models trained for 3 epochs (150,000 steps) with cosine schedule, 5% warm-up, peak learning rate 3e-4 (100M and 650M), AdamW (β = 0.9, 0.95, weight decay 0.01), batch size 1,024 cells. The 100M model took 3 days and the 650M model 8 days on 256 H100 GPUs, using only data parallelism on Megatron-LM Core because each model fits on a single GPU. 100,000 cells were held out for validation.

### 3.3 Scaling study

Models at 3M, 10M, 20M, 30M, 50M, 100M and 650M parameters were trained with identical hyperparameters, varying only size.

### 3.4 Downstream protocols

To match scFoundation, cell type annotation fine-tunes the last encoder layer plus a two-layer MLP head with weighted cross-entropy on the same splits; perturbation prediction feeds per-gene representations as node features into GEARS.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Scaling | 3M → 650M, validation MSE | Loss improves with size, but gains flatten after 100M; no clean NLP-style power law |
| Zero-shot clustering | Zheng68K, Leiden on 100M embeddings vs. scFoundation and scVI | Higher ARI, NMI and silhouette than both (values in a figure) |
| Cell type annotation | Macro F1, Zheng68K / Segerstolpe | AIDO.Cell 100M 0.761 / 0.910; scFoundation 0.736 / 0.914; CellTypist 0.725 / 0.812; scBERT 0.67 / 0.67 |
| Perturbation | GEARS on Norman et al., MSE on DE genes (1 unseen / 0/2 / 1/2 / 2/2 unseen) | AIDO.Cell 0.187 / 0.118 / 0.201 / 0.232; scFoundation 0.189 / 0.129 / 0.192 / 0.216; GEARS 0.222 / 0.158 / 0.245 / 0.240 |

The most useful finding is negative as much as positive: with a dense architecture and 50M cells, validation loss stops improving much beyond 100M parameters, which the authors attribute either to irreducible biological/technical noise or to MSE scaling less favourably than cross-entropy, and which points at data quality and diversity as the bottleneck. On downstream tasks AIDO.Cell 100M is roughly on par with scFoundation 100M (better on Zheng68K annotation and some perturbation splits, worse on others), so the case that dense attention beats sparse encoding is not decisive. The 650M model is not evaluated downstream.

## 5. Related work

- **[scFoundation](scfoundation.md)**: AIDO.Cell reuses its pretraining corpus, RDA objective, value embedding, downstream protocols and splits; the change is a dense full-attention encoder in place of the sparse encoder plus Performer decoder. It is the main baseline.
- **[xTrimoGene](xtrimogene.md)**: source of the auto-discretisation scheme, and the architecture AIDO.Cell deliberately moves away from.
- **[scBERT](scbert.md)** / **[scHyena](schyena.md)**: also keep the full transcriptome but use approximate (Performer) or subquadratic (Hyena) operators, the inductive biases AIDO.Cell argues against.
- **[Geneformer-V2](geneformer-v2.md)**: a parallel scaling study (up to 316M parameters on ~104M cells) that, unlike AIDO.Cell, reports scaling laws under a rank-based cross-entropy objective.

## 6. Limitations and open questions

- Downstream evaluation covers only the 100M model and three task families, all on established benchmarks (Zheng68K, Segerstolpe, Norman) with modest margins and small hyperparameter sweeps.
- The plateau after 100M is not explained; the paper suggests noise or the MSE objective, but no experiment separates these causes.
- Dense attention over ~19,000 tokens per cell is expensive at inference too; inference cost is not reported.
- How the cell embedding for zero-shot clustering is pooled is not specified in the text.
- The corpus is human only, identical to scFoundation's, so gains cannot come from new data; whether more diverse data would restore scaling is left open.
