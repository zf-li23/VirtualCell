---
node: scGPT-spatial
status: done
filled: 2026-12-14
---

# scGPT-spatial

> Continual pretraining of scGPT on 30M spatial cells and spots, adding a protocol-routed mixture-of-experts decoder and an objective that reconstructs a cell's expression from its spatial neighbours' embeddings, so one model handles Visium, Visium HD, MERFISH and Xenium.

| At a glance | |
|---|---|
| Architecture | scGPT transformer (12 layers, 8 heads, d = 512) initialised from scGPT-human, plus modality embedding and a 4-expert top-2 MoE MLP decoder |
| Input | scGPT tokens: gene IDs + binned expression for up to 600 context genes, a CLS token; patches of a cell and its spatial nearest neighbours as a mini-batch |
| Objective | Generative gene expression prediction (MSE) at three levels: per gene (GEP), from the cell's own CLS embedding (intra-spot), and from the mean CLS embedding of its k nearest neighbours (inter-spot) |
| Parameters | not reported |
| Training data | SpatialHuman30M: about 30M human cells/spots, 821 slides, 20+ tissues; Xenium 48%, MERFISH 40%, Visium + Visium HD 12%; 75% cancer samples; 4 epochs on 4 A100s |

## 1. Problem and motivation

Foundation models pretrained on scRNA-seq treat each cell in isolation and have never seen the distributions of spatial assays. Spatial technologies differ a lot from each other: Visium measures the whole transcriptome on multi-cell spots, while MERFISH and Xenium measure single cells with a few hundred preselected genes. The authors want a single model that harmonises these protocols, captures which cell states co-localise, and still benefits from what scGPT learned on dissociated data.

## 2. Core idea

Do not start from scratch: initialise from [scGPT](scgpt.md) and keep its tokenisation, masked-attention generative objective and vocabulary, then continue training on spatial data with two additions.

1. **Protocol-aware decoding.** A learned modality embedding is concatenated to the transformer outputs (not the inputs), and expression is decoded by a mixture-of-experts head with four expert MLPs and top-2 gating. The intent is that technical differences between protocols are absorbed by the modality embedding and the experts, leaving the shared transformer to produce protocol-agnostic cell embeddings.
2. **Neighbourhood supervision without coordinates.** Coordinates are never fed into the model. They are used only to build mini-batches: each batch is a "patch" of a cell and its n − 1 nearest neighbours. Within a patch, a cell's query genes must be predicted not only from its own CLS embedding but also from the average CLS embedding of its k nearest neighbours. This pushes the embeddings to carry information about what surrounds a cell, while keeping the model applicable to any slide regardless of coordinate system.

## 3. Method

### 3.1 Overview

```text
slide ──> kNN graph on coordinates ──> patch = cell + (n-1) nearest neighbours (one mini-batch)
each cell: [CLS] + context genes (id + binned value, non-zero only) + query genes (id only, 1:1 zero/non-zero)
   │
   ▼
scGPT transformer (masked attention: query genes attend to context, not to each other)
   │                                   │
   ├─ query gene embeddings h_j        └─ CLS spot embedding h_s
   │   ⊕ modality embedding                ⊕ modality embedding
   ▼                                    ▼
 MoE decoder (4 experts, top-2) ──> GEP loss        h_s · q_j ──> intra-spot loss
                                    mean(h_s of k nearest neighbours) · q_j ──> inter-spot loss
```

### 3.2 Data and normalisation

SpatialHuman30M is drawn mainly from 10x Genomics and Vizgen releases, CELLxGENE and GEO. Only genes in the scGPT-human vocabulary are kept. To make protocols comparable, a two-level mean normalisation is applied: each slide is divided by the mean of its non-zero values, then each gene's non-zero values are divided by its corpus-level non-zero mean (which also down-weights housekeeping genes). Expression is then binned within each cell as in scGPT.

### 3.3 Training objectives

All three losses are mean squared error on query gene expression and weighted equally. The proportion of genes to predict is sampled from 0.25, 0.5 or 0.75. GEP decodes each query gene from its own transformer output via the MoE head; intra-spot (scGPT's GEPC) decodes from the cell's CLS embedding; inter-spot decodes from the neighbourhood-averaged CLS embedding, which lets gradients flow into neighbouring cells' representations. Slides without coordinates are batched randomly.

### 3.4 Downstream use

- **Integration and clustering**: zero-shot CLS embeddings + Louvain; for single-slide domain clustering the model is fine-tuned with the same spatial objectives plus scGPT's elastic cell similarity loss.
- **Deconvolution and imputation**: embeddings of spots and reference cells are concatenated to expression and used inside Tangram's mapping optimisation. For imputation, the reference is first summarised by K-means centroids in embedding space.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Multi-modal integration (zero-shot) | Fetal lung, Visium + Xenium on shared genes | AvgBIO 0.86 vs PCA 0.68 and Seurat v4 0.25; PCA splits stromal cells by modality, Seurat over-mixes stromal and epithelial |
| Multi-slide integration (zero-shot) | 5 MERFISH fetal thalamus slices of different orientations | AvgBIO 10–15% above baselines; batch mixing comparable to Seurat v4 |
| Spatial domain clustering (fine-tuned) | Visium human DLPFC, 12 slides | Up to 8–10% higher ARI than SpaGCN and stLearn, using transcriptome only |
| Deconvolution | 10 Visium breast slides, scRNA/snRNA atlas reference, dominant cell type | Mean macro F1 0.58, 6% above Tangram; Cell2location described as over-smoothed |
| Imputation | MERFISH thalamus with scRNA-seq reference (6 genes); Xenium fetal lung with Visium reference (5 genes) | Median Pearson above 0.6 on MERFISH; higher correlation than Tangram on both |

The most interesting piece is the inter-spot objective: a way to inject spatial context into a cell-level transformer through batching and loss design only. Results, however, should be read as early evidence. Each task uses one dataset, baselines are few (PCA and Seurat for integration; Tangram for imputation), the imputation tests cover only 5–6 genes, and the deconvolution and imputation pipelines are Tangram with extra embedding features rather than a new method. There is no ablation separating the contributions of continual pretraining, the MoE decoder and the inter-spot loss, and no comparison with scGPT-human without spatial pretraining.

## 5. Related work

- **[scGPT](scgpt.md)**: the parent model; scGPT-spatial reuses its architecture, weights, vocabulary, binning and GEP/GEPC objectives, adding the MoE decoder, modality embedding and inter-spot objective.
- **[Nicheformer](nicheformer.md)**: also trains on spatial data without encoding coordinates and also adds technology tokens, but uses rank tokens and MLM and does not use neighbourhoods at all in pretraining; scGPT-spatial uses neighbours as a training signal.
- **[Novae](novae.md)**: models the neighbourhood explicitly with a graph network and outputs niche-level representations, whereas scGPT-spatial keeps a single-cell transformer and only lets neighbours enter through the loss.
- **[Tangram](https://doi.org/10.1038/s41592-021-01264-7)**: the mapping framework scGPT-spatial plugs its embeddings into for deconvolution and imputation.

## 6. Limitations and open questions

- No ablations: it is unclear how much each design (initialisation from scGPT, MoE decoder, inter-spot loss, normalisation) contributes, and whether the MoE experts actually specialise by protocol.
- Patch size n and neighbourhood size k are not reported in the main text.
- Spot-level (Visium) and cell-level (Xenium, MERFISH) data share one CLS embedding space; what a "neighbourhood mean" means for multi-cell spots versus single cells is not discussed.
- Evaluation is narrow (one dataset per task, few baselines, small numbers of imputed genes), and many results are percentages relative to baselines rather than absolute numbers.
- The authors note future directions: adding histology, handling the higher sparsity of imaging assays, and other modalities such as proteomics.
