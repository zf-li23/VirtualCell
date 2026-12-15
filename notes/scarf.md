---
node: SCARF
status: done
filled: 2026-12-14
---

# SCARF

> SCARF is a paired RNA + ATAC foundation model: two modality-specific encoders (a modified Mamba backbone) are pretrained by masked reconstruction on 2.7 million 10x Multiome cells, and their [CLS] embeddings are aligned CLIP-style, so one model gives joint cell embeddings, cross-modal matching and (retrieval-based) translation.

| At a glance | |
|---|---|
| Architecture | Separate RNA and ATAC encoders built on a modified Mamba backbone, with [CLS] projections into a shared space |
| Input | RNA: 19,365 protein-coding genes, normalised and divided by corpus-wide gene medians, rank-tokenised (GeneCompass-style), with a [CLS] token. ATAC: peaks of a 1,743,872-peak reference set, binarised and TF-IDF weighted |
| Objective | Per-modality masked token reconstruction + inter-modality contrastive loss (CLIP-style, with a queue of negatives) + clipping-based regularisation, as a weighted sum |
| Parameters | not reported (not stated in the paper text) |
| Training data | X-Omics: 2.7 million cells from 454 public 10x Multiome datasets in GEO, 21 human tissues, all reprocessed from raw reads |

## 1. Problem and motivation

Integration tools for scRNA-seq + scATAC-seq (scGLUE, uniPort, Seurat, Harmony and others) are trained per dataset, often through graph-based alignment, and do not learn priors that transfer across datasets. Foundation models exist for RNA (scGPT, Geneformer, scFoundation, GeneCompass) and for DNA (DNABERT), but, according to the authors, none had been built specifically for joint analysis of paired RNA and ATAC. SCARF is meant to fill that gap with a large uniformly processed multiome corpus.

## 2. Core idea

- **Large, uniformly reprocessed multiome corpus.** All 454 datasets go from SRA/BAM through Cell Ranger ARC, a common QC and one reference peak set (peaks called per sample with ArchR, then quantified against a 1.74M-peak union). Cross-dataset features are therefore consistent.
- **Modality-specific learning plus a shared space.** Masked reconstruction inside each encoder learns modality-specific structure, and CLIP-style contrastive alignment of paired cells learns what is shared. Concatenating the two [CLS] embeddings gives a joint cell representation. Each modality's embedding can also stand in for the other.
- **Mamba backbone** for long gene and peak sequences at linear cost.

## 3. Method

### 3.1 Overview

```text
10x Multiome raw data (454 datasets) ──Cell Ranger ARC + QC──>
   RNA: protein-coding genes → normalise, log1p, ÷ corpus median → ranked gene tokens + [CLS]
   ATAC: fragments → reference 1.74M peaks → binarise → TF-IDF → peak tokens + [CLS]
        │                                   │
   RNA encoder (Mamba-based)          ATAC encoder (Mamba-based)
        │ masked reconstruction           │ masked reconstruction
        ▼                                   ▼
   [CLS]_RNA ──proj──┐               ┌──proj── [CLS]_ATAC
                     └─ CLIP contrastive loss (queue of negatives) ─┘
        │
downstream: concat embeddings (joint representation)
            cross-modal matching (embeddings + Sinkhorn OT)
            ATAC→RNA translation (KNN lookup in a reference)
            few-shot annotation (logistic regression on embeddings)
```

### 3.2 Training

- Loss: weighted sum of RNA reconstruction, ATAC reconstruction, contrastive alignment and regularisation (described as clipping-based penalties to limit outlier influence).
- AdamW (weight decay 0.001), cosine schedule with 1,000 warm-up steps, peak learning rate 5e-4, batch size 32, 4 epochs on 8 GPUs with mixed precision. A dynamic queue of RNA/ATAC embeddings supplies more negatives for contrastive learning.

### 3.3 Downstream procedures

- **Matching**: RNA and ATAC embeddings of unpaired cells are aligned further with the Sinkhorn optimal-transport algorithm before pairing.
- **Translation**: zero-shot and retrieval-based. For each query cell, find its 10 nearest reference cells (cosine) in one modality's embedding space and take a softmax-weighted average of their profiles in the other modality.
- **Annotation**: logistic regression on SCARF embeddings, trained on 10% of cells and tested on the other 90%.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot cell representation | hBrain, hPBMC (10x) and a BMMC dataset; vs scGPT, scFoundation (RNA) and scBasset (ATAC) | The concatenated RNA+ATAC embedding is best on NMI, ARI, AMI, ASW, homogeneity and AvgBio across all three datasets (figures) |
| Cross-modal matching | 10x PBMC multiome, 12,073 cells, 15 types; vs scGLUE, Seurat, Harmony, LIGER, uniPort, scVI | Highest matching probability and lowest FOSCTTM. Cell-type matching accuracy 0.854, second to Harmony. Above 0.8 for 9 of 15 cell types |
| ATAC → RNA translation | PBMC, retrieval from a reference | Predicted RNA embeddings preserve cell-type structure. Per-gene correlation of predicted vs measured expression Pearson r = 0.70–0.87 for example genes (FCGR3A, CD247 …) |
| Few-shot annotation | 10% reference / 90% query | Accuracy, macro F1, recall and precision all above 0.75, better than scFoundation |

The point to remember is the corpus and the two-tower design: uniform reprocessing of 2.7M multiome cells plus CLIP-style alignment yields embeddings in which either modality can query the other. Caveats: most results appear as figures, with few numbers in the text. The single-modality baselines are compared against a concatenation that uses both modalities, which is not a like-for-like comparison. "Translation" is nearest-neighbour retrieval from a paired reference, not generation, so it cannot produce profiles absent from the reference. The gene-level correlations are shown for hand-picked marker genes. Matching and translation are tested on a single PBMC dataset.

## 5. Related work

- **[GeneCompass](genecompass.md)**: SCARF adopts its rank-based RNA tokenisation (normalise by corpus-wide gene medians).
- **[scGPT](scgpt.md), [scFoundation](scfoundation.md)**: RNA-only foundation models used as baselines. SCARF's claim is that adding ATAC in a jointly pretrained model improves cell representations.
- **[EpiAgent](epiagent.md)**: SCARF's ATAC input (binarised peaks over a fixed reference, TF-IDF weighted) resembles EpiAgent's cell-sentence preprocessing, but SCARF pretrains ATAC jointly with paired RNA.
- **[EpiFoundation](epifoundation.md)**: also uses paired multiome data, but only as supervision (ATAC → binary gene expression). SCARF encodes both modalities and aligns them symmetrically.
- **[CLM-X](clm-x.md)**: a contemporaneous RNA + ATAC foundation model aimed at the same paired-multiome setting.
- **[scGLUE](https://doi.org/10.1038/s41587-022-01284-4) / [uniPort](https://doi.org/10.1038/s41467-022-35094-8)**: per-dataset integration methods that SCARF aims to replace with a pretrained, transferable model.

## 6. Limitations and open questions

- The paper text does not describe how ATAC peaks are turned into tokens for the encoder in detail (how many peaks per cell, ordering, value embedding), nor the model size or masking ratio. The code suggests peak-ID tokens with IDF values, but I did not verify this in depth.
- The text calls Mamba a mechanism with "self-attention and gating", and the RNA encoder is described as applying self-attention. Exactly how much of each encoder is attention and how much is Mamba is unclear.
- The abstract says "multiple tissues and species", but the methods describe a human-only corpus.
- Zero-shot translation depends on a paired reference that covers the query's cell types.
- Evaluation covers few datasets, mostly PBMC. There are no perturbation or regulatory-element analyses, although the discussion mentions such applications.
