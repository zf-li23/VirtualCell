---
node: AIDO.Tissue
status: done
filled: 2026-12-14
---

# AIDO.Tissue

> Feeds a cell together with its k nearest spatial neighbours as one flattened multi-cell gene sequence into an xTrimoGene-style asymmetric encoder–decoder, so attention can relate genes across neighbouring cells while only the centre cell's masked expression is reconstructed.

| At a glance | |
|---|---|
| Architecture | Asymmetric transformer encoder–decoder (xTrimoGene style): encoder on expressed genes of all cells, decoder on the centre cell only |
| Input | Centre cell + k ∈ {8, 16, 32, 64} nearest neighbours; each gene token = gene embedding + expression-value MLP embedding + 2D rotary position over (gene index, cell index); 19,264-gene vocabulary |
| Objective | MSE on masked expression values of the centre cell, with column-wise masking (the same gene masked in all cells) |
| Parameters | 3M, 60M |
| Training data | About 22M cells from about 76 slides (Vizgen, NanoString, 10x Genomics) |

## 1. Problem and motivation

Single-cell foundation models are trained on dissociated cells, and the spatially aware ones that existed (CellPLM, [Nicheformer](nicheformer.md)) still process each cell as a single sample, so they lack "gene-level cross-cell attention": a gene in one cell cannot directly attend to genes in its neighbours. The authors argue that cell behaviour depends on immediate neighbours, so neighbourhood context should be built into pretraining. The obstacle is cost: putting many cells' full gene profiles into one transformer sequence is expensive.

## 2. Core idea

Treat a spatial neighbourhood like a multiple sequence alignment in protein language models: stack the centre cell and its neighbours into a matrix of cells × genes and let the model read it jointly. Two choices make this tractable and meaningful:

- **Asymmetric encoder–decoder.** As in xTrimoGene, the encoder only sees non-zero (expressed) genes, which shrinks the sequence a lot given the sparsity of spatial data. Zero and masked positions are filled back in before a decoder, and only the centre cell is decoded.
- **Column-wise masking.** When a gene of the centre cell is masked, the same gene is masked in all neighbours too, so the model cannot just copy the value from a neighbour and must infer it from other genes across cells.

## 3. Method

### 3.1 Overview

```text
cell + k nearest neighbours (by spatial distance)
   │ stack expression ──> (k+1) × 19,264 matrix
   │ column-wise mask (same genes across all cells; zero and non-zero, different ratios)
   │ flatten; token = gene emb + value MLP emb + 2D RoPE(gene idx, cell idx)
   ▼
encoder: only expressed, unmasked tokens of all cells (cross-cell attention)
   │
   ▼
keep centre-cell outputs, re-insert zero + mask embeddings to full length
   │
decoder (centre cell only) ──> MLP ──> expression values ──> MSE on masked positions
```

### 3.2 Pretraining setup

Trained for 150,000 iterations with global batch 128, Adam (β2 = 0.95, weight decay 0.01), cosine schedule peaking at 2e-4. Models of 3M and 60M parameters were trained with each neighbourhood size k ∈ {8, 16, 32, 64}. Coordinates are used only to choose neighbours; they are not embedded.

## 4. Results

Downstream tasks follow the Nicheformer benchmark: cell type and niche classification on CosMx human liver, density regression on Xenium human lung.

| Task | Setting | Main result |
|---|---|---|
| Neighbourhood scaling | Niche fine-tuning, 3M model, k = 8 → 64 | Validation F1 rises consistently with k; similar trend for 60M |
| Model scaling | 3M vs 60M at k = 32 | Only marginal gain, smaller than going from k = 32 to 64 at 3M |
| Cell type prediction | CosMx liver, 22 types | F1 0.77 vs Nicheformer 0.73 and CellPLM 0.76 |
| Niche prediction | CosMx liver, 6 zonation niches | F1 0.75 vs Nicheformer 0.50 and CellPLM 0.52 |
| Cell density prediction | Xenium lung, local cell-type proportions | MAE 4.583 vs CellPLM 5.926 and Nicheformer 7.084 |

The key claim is that, for spatial modelling, the number of neighbouring cells in the input matters more than parameter count. That is plausible but rests on one fine-tuning task (niche prediction) and two model sizes. The large niche gain is also not surprising: niche labels in liver are zonation regions, and a model that sees 32–64 neighbours at prediction time has direct access to local context that single-cell models do not. This is a short workshop paper; comparisons are on single datasets, and it is not stated whether baselines were fine-tuned in the same way.

## 5. Related work

- **[xTrimoGene](xtrimogene.md)**: the asymmetric encoder–decoder and zero/non-zero masking scheme are taken from it; AIDO.Tissue extends the input from one cell to a multi-cell neighbourhood.
- **[Nicheformer](nicheformer.md)**: provides the downstream benchmark; AIDO.Tissue contrasts its single-cell-per-sample design with explicit multi-cell input.
- **[CellPLM](cellplm.md)**: the other spatial baseline, which models cell–cell relations at the cell-embedding level rather than gene-level attention across cells.
- **[scGPT-spatial](scgpt-spatial.md)** and **[SToFM](stofm.md)**: other ways to bring neighbours in — through a neighbourhood loss or through a cell-level transformer over many cells — whereas AIDO.Tissue mixes neighbours at the gene-token level.

## 6. Limitations and open questions

- The description is brief: the mask ratios, encoder/decoder depths, how the 60M model is configured, and whether the model starts from an existing AIDO.Cell checkpoint are deferred to the appendix or not given.
- The design has no notion of distance or geometry beyond neighbour order; the cell index in the rotary position does not encode where neighbours are.
- Sequence length grows with k times the number of expressed genes; scaling beyond 64 neighbours and to whole-transcriptome spot data is untested.
- Evaluation covers only three tasks on two datasets, all taken from the Nicheformer benchmark, and the baselines' setup (frozen vs fine-tuned) is not stated in the main text.
- Inference also needs neighbours, so the model cannot be applied to dissociated scRNA-seq the way Nicheformer can.
