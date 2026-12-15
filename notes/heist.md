---
node: HEIST
status: done
filled: 2026-12-14
---

# HEIST

> A hierarchical graph transformer that represents a tissue as a spatial cell graph whose nodes each contain a gene co-expression graph, passes messages within and across the two levels, and computes gene embeddings from graph context instead of a fixed vocabulary, so it transfers to unseen genes and to spatial proteomics.

| At a glance | |
|---|---|
| Architecture | 10 HEIST layers, each: cell-graph transformer + gene-graph transformer (sparse, edge-restricted attention), then directional cross-level attention (genes ← parent cell, cell ← pooled genes); 3-layer GIN decoder; hidden size 128 |
| Input | Voronoi-adjacency graph of cells with coordinates; per cell type, a mutual-information co-expression network over HVGs (after MAGIC denoising) carrying that cell's expression; nodes initialised with rank-based and sinusoidal positional encodings |
| Objective | Contrastive (cell–cell, gene–gene, cell–gene; positives = same type within radius r, negatives = different type within r) + masked autoencoding of coordinates and expression + orthogonality regulariser |
| Parameters | not reported |
| Training data | 22.3M cells, 124 tissue slices, 15 organs; 13.3M 10x Genomics (Xenium), 8.7M Vizgen (MERFISH), 360K SEA-AD; 4 L40s GPUs, early-stopped around epoch 5–6 |

## 1. Problem and motivation

Single-cell foundation models (scGPT, scFoundation) ignore cell–cell structure; CellPLM and [scGPT-spatial](scgpt-spatial.md) add spatial information but rely on a fixed gene vocabulary, and transformer models treat a cell's genes as a fully connected set, ignoring co-expression structure. Graph methods like STAGATE and GraphST capture neighbourhoods but are trained per dataset. A fixed vocabulary is especially limiting for spatial proteomics, where markers are proteins absent from transcript vocabularies. HEIST aims at a pretrained spatial model that couples within-cell gene programs with between-cell neighbourhoods and is not tied to specific genes.

## 2. Core idea

Build a two-level graph and let the levels talk to each other:

- **Lower level**: for each cell type, a gene co-expression network (edges where mutual information between denoised genes exceeds a threshold); each cell carries its own expression on its type's network.
- **Upper level**: a spatial cell graph from Voronoi adjacency.

At every layer, attention runs within each graph (only along edges), then a directional cross-level step lets each gene attend to its parent cell's embedding and each cell attend to a pooled summary of its genes. A gene's representation therefore depends on its co-expression neighbours, its expression and the spatial context of its cell.

Because genes are identified by structural position and expression rank rather than a learned per-gene token, any measured feature set — including protein markers — can be plugged in by building its co-expression graph. That is the basis of the claimed proteomics transfer without retraining.

## 3. Method

### 3.1 Overview

```text
preprocess: filter, normalise, HVGs, MAGIC denoising
  ├─ cell types (given or Leiden) ──> per-type gene co-expression graph (mutual information > τ)
  └─ coordinates ──> Voronoi adjacency ──> spatial cell graph
init: cell PE (sinusoidal on position), gene PE (rank-based + sinusoidal)
        │
10 × HEISTLayer:
   intra-level:  CellGraphTransformer(cell graph)   GeneGraphTransformer(each cell's gene graph)
   cross-level:  gene ← attend(parent cell)          cell ← attend(mean/diffpool of its genes)
        │
cell embeddings Z_c, gene embeddings Z_g
   ├─ contrastive: c↔c, g↔g, c↔g (spatially local, cell-type-aware positives/negatives)
   └─ GIN decoder ──> masked coordinates + masked expression (MSE)
   + orthogonality on Z;  weight between losses = σ(γ), γ learnable
```

### 3.2 Graph construction

Co-expression networks are built per cell type, not per cell, so all cells of a type share edges but differ in node values. The threshold τ is adaptive (the appendix shows it beats a constant threshold). The spatial graph uses Voronoi neighbours rather than k-nearest neighbours or a radius.

### 3.3 Cross-level message passing

The cross step is a directional attention layer: queries come from the receiving level, keys and values from the sending level. Genes receive their parent cell embedding (repeated over genes); cells receive an aggregation of their gene embeddings. The authors argue this keeps the roles of the two levels distinct, unlike concatenation or symmetric attention.

### 3.4 Pretraining objectives

Contrastive positives are cells of the same type within radius r; negatives are cells of a different type within r, so the loss separates neighbouring but distinct populations. Masked autoencoding hides cell coordinates and gene values and reconstructs them with the GIN decoder. A learnable sigmoid weight balances the two, and an orthogonality term decorrelates embedding dimensions. Downstream, the encoder is frozen; an MLP head is trained or the decoder fine-tuned.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Clinical outcome prediction (AUC-ROC) | Xenium placenta; CODEX colon (Charville), neck (UPMC, DFCI); MIBI melanoma | Best in 6 of 7 tasks; e.g. melanoma response 0.866 vs best baseline 0.600; placenta condition 0.769 vs 0.682; UPMC recurrence 0.835 vs Space-gm 0.863 (the one loss) |
| Cell type annotation (F1) | SEA-AD brain, MERFISH lung cancer, Charville, UPMC, DFCI | Best on 4 of 5; SEA-AD 0.9953 vs CellPLM 0.6701; UPMC 0.2826 vs aligned scGPT-spatial 0.2195; MERFISH lung 0.5126 vs scGPT-spatial 0.5671, which was pretrained on that dataset |
| Gene imputation (Pearson) | Placenta and skin, sparsity-stratified masking | Fine-tuned 0.821 and 0.807 vs best baselines CellPLM 0.801 and scGPT-spatial 0.740; zero-shot only 0.574 and 0.350 |
| Ligand–receptor edge prediction | Linear probe on concatenated cell embeddings | AUC-ROC 0.995 |
| Cell clustering / subpopulations | SEA-AD, MERFISH lung, proteomics sets | Finds spatially distinct L4-IT subclusters with different neighbourhood compositions, which CellPLM and scGPT-spatial do not |
| Efficiency | Embedding extraction | 8× faster than scGPT-spatial, 48× faster than scFoundation |
| Ablation | All tasks | Removing hierarchy or spatial information hurts most; cross-level passing and contrastive loss matter for classification, MAE for imputation; pretraining matters for clinical prediction |

The most memorable point is the vocabulary-free gene representation: on proteomics, models with fixed vocabularies could use only 6 of UPMC's 28 markers, while HEIST uses all of them, which explains much of its margin there. Caution is warranted elsewhere. The clinical datasets are small (high variance in many baselines), and the gap on proteomics partly reflects baselines' inability to read the input rather than better modelling. Imputation needs fine-tuning, and the preprocessing itself uses MAGIC, also a baseline. The SEA-AD annotation score of 0.995 is far above all others and would benefit from independent confirmation. Graph construction depends on cell type labels or clustering, so "cell type" information enters the input.

## 5. Related work

- **[Novae](novae.md)**: the other graph-based spatial foundation model; Novae works on neighbourhood subgraphs with cell features from summed gene embeddings, while HEIST adds an explicit gene-level graph inside each cell. Novae fails with "not enough markers" on several proteomics sets in HEIST's benchmark.
- **[scGPT-spatial](scgpt-spatial.md)** and **CellPLM**: transformer-based spatial models with fixed vocabularies; HEIST contrasts its sparse co-expression attention and vocabulary-free genes with their fully connected gene sets.
- **[SToFM](stofm.md)**: also combines a gene-level and a cell-level model, but sequentially (cell encoder then spatial transformer); HEIST interleaves the two levels at every layer.
- **[STAGATE](https://doi.org/10.1038/s41467-022-29439-6), [GraphST](https://doi.org/10.1038/s41467-023-36796-3)**: dataset-specific graph models for spatial domains used as baselines.
- **[MAGIC](https://doi.org/10.1016/j.cell.2018.05.061)**: used to denoise expression before building co-expression networks, and as an imputation baseline.

## 6. Limitations and open questions

- Co-expression networks require cell type labels or Leiden clusters and are shared across all cells of a type; cell-specific regulatory differences are expressed only through node values, and errors in clustering propagate into the graph.
- MAGIC denoising and HVG selection are part of the input pipeline, so the model sees smoothed data; how much of downstream performance comes from preprocessing is not separated.
- The vocabulary-free design means the same gene in different datasets has no shared identity; cross-dataset gene-level comparisons rely only on graph context and rank.
- Zero-shot imputation is weak; fine-tuning the decoder is needed.
- Several downstream datasets are small, and some baselines were adapted (aligned vs unaligned markers), which complicates comparison.
- Pretraining uses only single-cell-resolution transcriptomics (Xenium, MERFISH); behaviour on spot-based data is not reported.
