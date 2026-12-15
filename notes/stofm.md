---
node: SToFM
status: done
filled: 2026-12-14
---

# SToFM

> A two-stage spatial foundation model: a Geneformer cell encoder adapted to spatial data produces cell embeddings, and an SE(2)-invariant transformer over sub-slices of about 1,000 cells plus "virtual cells" summarising the whole slice combines gene-, micro- and macro-scale information.

| At a glance | |
|---|---|
| Architecture | Cell encoder (Geneformer, 12 layers, d = 512) → SE(2) Transformer (4 layers, d = 256, Uni-Mol-style pair representation from pairwise distances) |
| Input | Sub-slice of about 1,000 neighbouring cells (embeddings + 2D coordinates) plus about 50 virtual cells from Leiden clusters of the whole slice |
| Objective | Domain adaptation: Geneformer masked gene modelling + contrastive loss; main stage: masked cell modelling (regress masked cell embeddings) + pairwise distance recovery (denoise perturbed coordinates) |
| Parameters | not reported |
| Training data | SToCorpus-88M: about 2,000 slices, 88M cells, 6 high-resolution technologies (MERFISH, Xenium, CosMx, Stereo-seq, Slide-seqV2, SeekSpace), human and mouse; about 20 days on 4 A100s |

## 1. Problem and motivation

A spatial transcriptomics slice holds information at three scales: tissue morphology and anatomical regions (macro), local cell–cell neighbourhoods (micro) and each cell's expression profile (gene). Existing foundation models capture at most one or two of these. [Nicheformer](nicheformer.md) uses spatial cells but ignores coordinates; CellPLM adds sinusoidal position embeddings of coordinates to cell tokens, which the authors regard as a first attempt. A slice may contain tens of thousands of cells, too many for a transformer to attend over at once, so a model must somehow keep the global layout while processing locally.

## 2. Core idea

Split the problem by scale and handle each with a dedicated mechanism:

- **Gene scale**: reuse a single-cell foundation model (Geneformer) as the cell encoder, continuing its pretraining on spatial cells to adapt to their lower gene coverage and higher dropout.
- **Micro scale**: cut the slice into spatially contiguous sub-slices of about 1,000 cells and model each with an SE(2)-invariant transformer, where pairwise distances enter as attention biases, so representations do not depend on how the slice is rotated or translated.
- **Macro scale**: cluster the whole slice (Leiden on embeddings and positions), average each cluster into a "virtual cell" with a mean embedding and centroid position, and add all virtual cells to every sub-slice. A cell near the edge of a sub-slice thus still sees a compressed map of the whole tissue.

The pretraining tasks mirror this: masked cell modelling forces the model to infer a cell's state from its neighbours and the tissue layout; pairwise distance recovery forces it to learn where cells should be given their expression and context.

## 3. Method

### 3.1 Overview

```text
ST slice (N cells: expression E, coordinates P)
   │
   ├─ gene scale: domain-adapted Geneformer ──> cell embeddings F
   ├─ macro scale: Leiden on (α·PCA(F) + (1-α)·P) ──> clusters ──> virtual cells (mean F, mean P)
   └─ micro scale: split by position into sub-slices of ~1,000 cells
                         │
         sub-slice = cells (F, P) + all virtual cells (~50)
                         │  distance matrix ──> Gaussian kernel ──> pair representation
                         ▼
             SE(2) Transformer (pair repr. as attention bias, updated each layer)
                 │                        │
          cell representations       pair representations
          MCM: regress masked F      PDR: recover distances of perturbed cells
```

### 3.2 Gene-scale domain adaptation

The cell encoder is initialised from Geneformer, which ranks genes by relative expression, and trained further on spatial cells with Geneformer's masked gene modelling plus a SimCSE-style contrastive objective. Virtual cells have no expression profile; only their averaged embedding is used, since averaged expression would be out of distribution for the encoder.

### 3.3 SE(2) Transformer

The architecture follows an SE(3) transformer from molecular modelling (Uni-Mol) adapted to 2D. Distances pass through a Gaussian basis module to initialise pair representations; at each layer the attention matrix from cell representations is added to the pair representation, which is then used as the attention scores. Node types distinguish real cells, virtual cells and padding.

### 3.4 Pretraining objectives and schedule

- **Masked cell modelling (MCM)**: mask 10% of real-cell embeddings (virtual cells are never masked) and regress them with MSE.
- **Pairwise distance recovery (PDR)**: add Gaussian noise to the coordinates of another 10% of cells and regress the clean distance matrix from pair representations. A cell is never both masked and perturbed.

Training proceeds in stages: one epoch of domain adaptation, then three epochs of the main stage with the cell encoder frozen for the first two (the SE(2) Transformer starts from scratch). In the last epoch both are tuned jointly, with the cell encoder re-run only on a random subset of cells in each sub-slice to save compute.

## 4. Results

Downstream evaluation mainly trains task heads on frozen representations, compared with scGPT, Geneformer, Nicheformer and CellPLM.

| Task | Setting | Main result |
|---|---|---|
| Tissue region segmentation | Human embryo Stereo-seq, 4 slices; cross-slice (train 3, test 1) | Average macro F1 0.8046 vs CellPLM 0.7722; cross-slice F1 0.4588 vs 0.3985 |
| Tissue region segmentation | DLPFC Visium (technology unseen in pretraining) | Average macro F1 0.6535 vs CellPLM 0.6219; cross-slice F1 0.6437 vs 0.5953 |
| Cell type annotation | Mouse brain Stereo-seq (25 types) and SeekSpace (8 types) | Macro F1 0.4951 vs 0.4186 (CellPLM) and 0.8362 vs 0.7575 (Nicheformer) |
| Zero-shot clustering | MERFISH mouse brain slice, Leiden vs cell types | ARI 0.953 / NMI 0.921 vs CellPLM 0.902 / 0.891, Nicheformer 0.531 / 0.607 |
| Deconvolution label transfer | Stereo-seq mouse liver, within and cross slice | Pearson 0.7666 and 0.7546 vs CellPLM 0.7458 and 0.7248 |
| Imputation | Xenium human skin, predict 50 of 377 genes, cross-slice | Pearson 0.4877 vs CellPLM 0.3985 |
| Ablation | Embryo cross-slice macro F1 | Cell encoder w/o adaptation 0.3745 → with adaptation 0.4155 → + SE(2) Transformer without virtual cells 0.4291 → full model 0.4588 |

The clearest message is that the gains are largest in cross-slice settings and that each scale adds something in the ablation; CellPLM, the only other baseline using coordinates, is consistently second. Caveats: differences on within-slice tasks are often small (e.g. SeekSpace accuracy 0.9289 vs 0.9256); baselines are evaluated only with head tuning; there are no spatial-domain-specific baselines (e.g. graph methods) or Novae-style models; each task uses one dataset.

## 5. Related work

- **[Geneformer](geneformer.md)**: provides the cell encoder and its masked gene modelling objective; SToFM adapts it to spatial data and stacks a spatial model on top.
- **[CellPLM](cellplm.md)**: the closest predecessor, which injects coordinates via positional embeddings into a cell-level transformer; SToFM replaces this with SE(2)-invariant pair biases and adds the macro-scale virtual cells.
- **[Nicheformer](nicheformer.md)**: pretrained on spatial cells but without coordinates; SToFM includes it as a baseline and cites its corpus as the previous largest.
- **[scGPT-spatial](scgpt-spatial.md)**: a contemporaneous alternative that keeps one single-cell transformer and uses neighbours only through the loss, rather than attending over a whole neighbourhood with explicit geometry.
- **[Uni-Mol](https://openreview.net/forum?id=6K2RM6wVqKu)**: the source of the SE(3)/SE(2) transformer with pairwise-distance attention bias and the distance-denoising idea.

## 6. Limitations and open questions

- Sub-slice size (about 1,000 cells), Leiden resolution and the mixing weight α are key hyperparameters; the authors note they matter, and the supplementary analysis claims robustness only within a range.
- Training excludes low-resolution spot data such as standard Visium, yet the DLPFC Visium result suggests some transfer; how well it handles multi-cell spots in general is unclear.
- The macro-scale summary depends on a clustering step done before the network, so tissue structure enters through a fixed, non-learned partition.
- Reported metrics are mostly with head tuning; full fine-tuning is mentioned only as supplementary.
- Each downstream task uses a single dataset, and absolute performance on cross-slice segmentation and imputation remains low (F1 below 0.5 on embryo cross-slice; Pearson below 0.5 for imputation).
- The authors list as future work more scales (e.g. pyramids), causal modelling of gene regulation, and adding ligand–receptor priors or pathology images.
