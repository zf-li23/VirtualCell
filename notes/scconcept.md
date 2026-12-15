---
node: scConcept
status: done
filled: 2026-12-14
---

# scConcept

> Replaces masked-gene reconstruction with a cell-level contrastive task. Two disjoint gene panels from the same cell must map to the same [CLS] embedding, which yields representations that are robust to gene panel and count distribution and transfer from dissociated scRNA-seq to targeted spatial assays.

| At a glance | |
|---|---|
| Architecture | 8-layer transformer encoder (d = 512, 8 heads, FFN 1024), [CLS] cell embedding; 16.8M trainable parameters |
| Input | A "cell view" (a subset of genes) encoded by local ranking: nonzero genes sorted by raw count within the cell, top 1,000 tokens, with positional encoding |
| Objective | Symmetric InfoNCE between two disjoint-panel views of each cell; after warm-up, negatives also include other cells in the same view (same panel); each mini-batch drawn from a single dataset |
| Parameters | 16.8M trainable |
| Training data | About 33M human cells from 241 CELLxGENE datasets (the same release as scGPT), dissociated whole-transcriptome assays only; 4 H100 GPUs for 48 h, about 1M steps |

## 1. Problem and motivation

Large single-cell foundation models often fail to beat PCA, scVI or other domain-specific methods. The authors trace part of this to the objective. Masked language modelling and next-token prediction train gene-level reconstruction, while users want cell embeddings, which these models get by averaging contextualised gene embeddings with no objective aimed at them directly. A second problem is technology diversity. Whole-transcriptome scRNA-seq, snRNA-seq and imaging-based panels of a few hundred genes differ in count distributions and in which genes are measured, and training on mixed technologies has not solved transfer to unseen ones. Earlier single-cell contrastive methods relied on weak augmentations (noise, dropout) or were not meant for large-scale pretraining.

## 2. Core idea

- **Cell views as augmentations.** A view is any subset of a cell's genes. Each step draws two non-overlapping panels, either random (from 400 genes up to the full transcriptome) or one of 14 real commercial spatial panels (Xenium, MERFISH/MERSCOPE, CosMx) with up to 50% gene dropout. Every cell in the batch is cut to both panels. Matching the two views of the same cell forces the embedding to reflect cell identity, not which genes happen to be measured, which directly simulates the scRNA-seq-to-spatial gap.
- **Intra-view negatives.** A gene can be absent either because it is outside the panel or because it is not expressed. Contrasting only across views lets the model cheat by detecting the panel. Adding other cells from the *same* view as negatives makes it discriminate cells by expression order, not panel membership.
- **Within-dataset batches.** All cells in a mini-batch come from one dataset, so negatives are hard (closely related cell types) and the model cannot use dataset-level technical differences to tell cells apart.
- **Local rank encoding.** Ordering genes by raw count within the cell, without global normalisation factors, is lossy but insensitive to library size and assay-specific distributions.

## 3. Method

### 3.1 Overview

```text
mini-batch of 512 cells from ONE dataset
        │
  sample two disjoint panels  (random size ≥400  |  real spatial panel + dropout)
        ├── view 1: cells ∩ panel1 ──► local rank (nonzero, top 1,000) ─► [CLS] + tokens ─┐
        └── view 2: cells ∩ panel2 ──► local rank ─────────────────────► [CLS] + tokens ─┤
                                                                                         │
                                         shared 8-layer transformer encoder ◄────────────┘
                                                         │
                                  [CLS] embeddings e¹_b, e²_b (cosine, learned temperature)
                                                         │
          symmetric InfoNCE: positive = same cell across views;
          negatives = other cells in the other view + other cells in the same view

scConcept+ : continue the same self-supervised loss briefly on the target data (no labels)
```

### 3.2 Training schedule

Adam with learning rate 1e-4 and 20k warm-up steps, during which only the easier cross-view loss is used before switching to the loss with intra-view negatives. Data loading needs true random access across 241 datasets so that each batch can be drawn from a single dataset. The 1M-step checkpoint is used throughout. Performance was still rising with more steps, at roughly logarithmic cost.

### 3.3 Downstream uses

- **Zero-shot**: kNN or linear-probe annotation, kNN imputation of held-out spatial genes (k = 10 reference neighbours), integration.
- **scConcept+**: label-free domain adaptation by continuing the contrastive loss on the target reference and query.
- **Gene panel information**: because InfoNCE lower-bounds mutual information, the trained model estimates MI between any two gene sets (for example a panel versus the whole transcriptome) on a batch of about 2,048 cells in seconds, which allows panels to be compared and extended greedily.
- **Atlas mapping**: a projection head is fine-tuned so that one "view" is the expression input and the other is the fixed atlas embedding (HLCA scANVI, 32-d), which lets spatial cells be placed in an existing integrated atlas space.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Cell type annotation | Bone marrow across sites, brain healthy→MS, skeletal muscle across donors; kNN on embeddings | Bone marrow: at least 5% higher macro F1 and 4% higher accuracy than scGPT, Geneformer and Nicheformer zero-shot, also above PCA and CellTypist; scConcept+ adds 1.8%; it overtook all baselines after 500k pretraining steps |
| Gene panel robustness | Same bone marrow query cut to a 265-gene Xenium immuno-oncology panel | Smallest drop in macro F1 versus full transcriptome among the compared methods |
| scRNA-seq → spatial label transfer | Alzheimer's snRNA-seq → MERFISH (139 genes); ovarian scRNA-seq → Xenium 5K | MERFISH: best zero-shot model but only slightly above normalised counts; Xenium 5K: comparable to PCA and counts; scConcept+ best on both (Xenium 5K macro F1 0.739, accuracy 0.712) |
| Spatial gene imputation | Pseudo-Xenium, MERFISH (6-fold, 40 held-out genes), two Xenium ovarian panels; against Tangram, PCA and counts | Best on the pseudo-spatial task; on real MERFISH zero-shot it trails Tangram, PCA and counts, while scConcept+ is best |
| Atlas mapping | Xenium lung sample (343 genes) mapped to HLCA, against scArches | Higher accuracy and macro F1 at all three annotation levels, with the largest margin at the finest level |
| Cross-technology integration | Liver sc/sn/Slide-seq; ovarian CosMx / Xenium / MERFISH (34 shared genes); scIB | Zero-shot clearly above other foundation models; scConcept+ comparable to PCA and scVI |

The most transferable lesson is that the choice of augmentation encodes the invariance you get. Training on gene-panel views is what makes a model trained only on dissociated data usable on imaging panels, and the MI-based panel design falls out of the same objective. Honest caveats come from the paper itself. On real spatial transfer the zero-shot model barely beats or merely matches normalised counts and PCA. The authors attribute part of this to labels that were produced from shared-gene counts, which favours those baselines. Many of the strongest wins are for scConcept+, which adapts to the test data, and only a few datasets are used per task.

## 5. Related work

- **[Nicheformer](nicheformer.md)**: from the same lab and the main spatial-aware baseline, pretrained with MLM on dissociated plus spatial data. scConcept sees no spatial data in pretraining yet transfers better, which the authors credit to the contrastive objective.
- **[Geneformer](geneformer.md)** / **[scGPT](scgpt.md)**: the MLM-style models whose averaged gene embeddings scConcept argues are suboptimal cell representations. scConcept matches scGPT's CELLxGENE release to make the comparison fair.
- **[Tabula](tabula.md)**: also uses a SimCLR-type cell contrastive term, but with value-resampling corruption next to a reconstruction loss. scConcept is purely contrastive, and its augmentation is gene-panel subsetting aimed at cross-technology invariance.
- **[Scimilarity](scimilarity.md)**: another cell-level metric-learning model, supervised by Cell Ontology triplets. scConcept is self-supervised and treats panel variation as the nuisance to be invariant to.

## 6. Limitations and open questions

- Zero-shot quality depends on how diverse the pretraining corpus is. Under-represented tissues need scConcept+ adaptation, which the authors acknowledge.
- It is encoder-only, so it cannot generate expression or predict perturbation responses without an added decoder.
- Local ranking keeps at most the top 1,000 expressed genes and discards magnitudes beyond order. Whether this hurts tasks that depend on quantitative expression is not studied.
- It is explicitly not a batch-correction method, and genuine biological shifts between technologies are not removed.
- Human only, and the model is small (16.8M parameters). How the objective scales with model size or with adding spatial data to pretraining is left open.
