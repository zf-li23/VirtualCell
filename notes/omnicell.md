---
node: OmniCell
status: done
filled: 2026-12-14
---

# OmniCell

> A single transformer for scRNA-seq and spatial data that serialises a cell and its spatial neighbours into one gene-token sequence with coordinate-based 2D rotary attention, embeds expression through a gene-routed mixture of experts, and predicts soft ranks of masked genes through a learned symmetric bilinear cell–gene head.

| At a glance | |
|---|---|
| Architecture | 10-layer transformer encoder (RMSNorm, SwiGLU, 2D-RoPE driven by cell coordinates), gene-aware MoE value embedder, symmetric bilinear output module; about 74M parameters |
| Input | Gene ID embedding + MoE embedding of soft-ranked expression (ranks rescaled to [0, 5]); scRNA-seq: one cell, coordinates (0, 0); spatial: centre cell + k nearest neighbours, each wrapped in `<RNA_START>`/`<RNA_END>` |
| Objective | Huber regression of soft ranks at masked positions, scored as pooled cell vector × symmetric matrix × token vector; plus MoE load-balancing loss |
| Parameters | about 74M |
| Training data | About 67M profiles: 38M human scRNA-seq cells (CELLxGENE, 45 tissues) + Stereo-seq spatial data (bin20 27.2%, cellbin 14.8%, mostly BGI internal, 26 tissues); 32 A100s |

## 1. Problem and motivation

Single-cell foundation models (scGPT, scFoundation, Geneformer) ignore space; the spatial extensions each miss something in the authors' view. [scGPT-spatial](scgpt-spatial.md) works at spot level and treats modalities in separate pipelines; [Nicheformer](nicheformer.md) does not model inter-cellular dependencies explicitly; CellPLM models cells, not genes within cells, and saw only 2M spatial spots. OmniCell aims to learn genes, cells and tissue organisation in one framework from a corpus where roughly 40% of the profiles are spatial.

## 2. Core idea

Three design choices carry the model:

1. **Neighbourhood serialisation with spatial positions.** A spatial sample is the concatenation of gene tokens from a centre cell and its nearest neighbours, so attention runs over genes across cells. Position is not a token index but each token's cell coordinates, injected through Qwen2-VL-style 2D rotary embeddings; dissociated cells simply get (0, 0), letting the same model ingest both data types.
2. **Gene-aware MoE value embedding.** Instead of binning, expression is converted to within-cell soft ranks and embedded by a DeepSeek-style MoE: shared experts capture generic magnitude patterns, and routing experts chosen by the gene's identity embedding give gene-specific encodings.
3. **Symmetric bilinear output.** For each cell segment in the sequence, a pooled cell vector and each gene token are combined through a learned symmetric matrix to predict that gene's soft rank. At inference the same matrix is eigen-decomposed and its top eigenvectors define a subspace onto which cell embeddings are projected, which the authors report as denoising.

## 3. Method

### 3.1 Overview

```text
scRNA-seq cell ──────────────┐        spatial centre cell + k neighbours
(non-zero genes, then HVG     │        (same gene selection per cell)
 zeros; coords (0,0))         │                 │
                              ▼                 ▼
   tokens: <RNA_START> g1..gn <RNA_END> [<RNA_START> ... <RNA_END>] ...
   embedding = gene ID emb + MoE(soft-rank value | gene emb)
                              │  mask part of the values
                              ▼
   10 × [RMSNorm → MHSA with 2D-RoPE(x, y of token's cell) → SwiGLU FFN]
                              │
   per cell segment c: pooled h_c;  score_i = h_c · W_sym · h_i
                              │
   Huber loss vs true soft rank at masked positions  (+ MoE load balance)
   inference: weighted mean over expressed genes ──> optional projection on top eigenvectors of W_sym
```

### 3.2 Input construction

Each gene is an Ensembl ID in a shared vocabulary. For scRNA-seq, non-zero genes are taken first and padded with high-variance zero genes. For spatial data, the same selection picks n genes from each of the 1 + k cells; the output head treats the sequence as C = 10 cell segments for spatial data and C = 1 for single cells. Mouse data are mapped by homology at evaluation time; pretraining is human only.

### 3.3 Two-stage pretraining

Training starts on spatial data, masking 30% of the centre cell's non-zero values and 5% of the neighbours' (zeros mostly kept), so the centre cell must be reconstructed largely from its neighbours. A second stage continues on scRNA-seq, masking 30% of non-zero and 10% of zero values. AdamW with a very small learning rate (1e-6) and batch 3,200 cells.

### 3.4 Gene embeddings

Cell-level gene embeddings are the contextual token outputs. Dataset-level gene embeddings propagate these through a cell-similarity graph with a GPR-GNN and average across cells; they are used to build co-expression modules.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Gene embedding quality | Zhou snRNA-seq brain | Higher ARI than scGPT, scFoundation, Geneformer when clustering cell-level gene embeddings; markers recovered; six co-expression modules matching cell types |
| Cell clustering (zero-shot) | Human kidney and blood, mouse brain and muscle | Highest ARI and NMI among pretrained models, including on mouse via homology |
| Cell type annotation | 5 scRNA-seq datasets incl. Zheng68k, hPBMC | Highest F1 and accuracy; CD34+ cells (0.29% of Zheng68k) at 94% accuracy, 13 points above scGPT and Geneformer |
| Spatial clustering | MERFISH mouse brain aging, 31 slices | Better NMI and ARI than scGPT-spatial and Nicheformer; e.g. slice 10_2 NMI 0.8792 vs 0.8365 and 0.3232 |
| Spatial domain delineation | osmFISH mouse cortex, multi-cell input | NMI 0.6623 / ARI 0.6108 vs SCAN-IT 0.6354, SpaGCN 0.4319, SEDR 0.2970, scGPT-spatial 0.2778, Nicheformer 0.2249 (NMI) |
| Spatial cell type annotation | 30 MERFISH spatial datasets | More accurate and stable F1 than scGPT-spatial, Nicheformer and cell2location |
| Tumour margin case study | Stereo-seq LC5-M liver cancer | Only method of six to separate a transition zone, enriched for inflammatory, complement and metallothionein signatures and immune cells |
| Ablation | Clustering and annotation | Removing the bilinear output hurts most; removing spectral projection or MoE value embedder hurts less; scRNA-only training is worse |

The most notable idea is using coordinates directly as rotary positions over a multi-cell token sequence, which makes one architecture fit both modalities. The evaluation is broad but mostly reported in figures; few numbers are given in the main text, and the ablation is shown only qualitatively. The "spatial deconvolution" claim in the abstract corresponds to cell type annotation on single-cell-resolution MERFISH, not deconvolution of multi-cell spots. The scGPT-spatial and Nicheformer baselines score very low on osmFISH domains; it is unclear whether they were used zero-shot with single-cell input while OmniCell used neighbourhood input. The tumour-margin finding is a single-sample qualitative case.

## 5. Related work

- **[scGPT-spatial](scgpt-spatial.md)**: also continues single-cell pretraining onto spatial data and also uses MoE, but in the decoder per protocol; OmniCell puts MoE in the value embedding routed by gene, and models neighbours as tokens rather than through a loss.
- **[Nicheformer](nicheformer.md)**: a joint scRNA-seq + spatial model without spatial dependencies; OmniCell uses it as a main spatial baseline.
- **[AIDO.Tissue](aido-tissue.md)**: the closest design — both flatten a centre cell and its neighbours into one gene-token sequence with 2D rotary positions; AIDO.Tissue's positions index (gene, cell) and it decodes only the centre cell, while OmniCell's positions are physical coordinates and it also trains on dissociated cells.
- **[CellPLM](cellplm.md)**: an earlier joint model working at the cell-token level, contrasted for missing intra-cellular gene interactions.

## 6. Limitations and open questions

- The spatial pretraining data are almost entirely Stereo-seq, much of it internal and not yet public; generalisation to imaging platforms rests on MERFISH and osmFISH evaluations.
- Key hyperparameters (number of neighbours k, genes per cell n, experts, threshold for the spectral projection) are not clearly stated in the text; C = 10 segments for spatial input suggests a centre cell plus nine neighbours, but this is not explicit.
- Using raw coordinates as rotary positions makes attention depend on absolute coordinates and their scale across platforms; how coordinates are normalised is not described.
- Baseline protocols (zero-shot vs fine-tuned, single-cell vs neighbourhood input) are not detailed enough to judge fairness of the large margins over scGPT-spatial and Nicheformer.
- The authors note weaker performance on very sparse spatial data and rare genes or cell types, high training cost, and no support for perturbation or temporal modelling.
