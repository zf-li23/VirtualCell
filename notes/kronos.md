---
node: KRONOS
status: done
filled: 2026-12-14
---

# KRONOS

> A DINOv2-trained ViT-S foundation model for multiplex spatial proteomics images that handles any number and identity of protein markers by embedding each marker channel separately with a shared convolution and tagging it with a fixed sinusoidal marker encoding.

| At a glance | |
|---|---|
| Architecture | ViT-S/16 (12 blocks) with a shared per-channel patch embedding, sinusoidal marker encoding and learnable 2D position encoding |
| Input | Multiplex fluorescence image patch (H×W×M markers); tokens = spatial location × marker; pretraining uses a nuclear stain plus two random markers per image |
| Objective | DINOv2 self-supervision: CLS self-distillation plus masked image modelling against an EMA teacher |
| Parameters | not reported (ViT-S/16) |
| Training data | SPM-47M: 47 million single-marker (3.67 million multiplex) 256×256 patches, 175 markers, 16 tissue types, 8 platforms (CODEX, MxIF, COMET, IBEX and others), 30 sources (56% public, 44% in-house); 125k iterations at batch size 1,024 |

## 1. Problem and motivation

Standard spatial proteomics analysis segments cells, averages marker intensities and assigns phenotypes by thresholds or rules. This treats markers independently, discards subcellular and textural patterns, and breaks down in crowded or artifact-prone regions. Vision foundation models built for RGB (DINOv2, UNI) cannot take inputs whose channel count and identity change from study to study, and earlier multi-channel models either fix the channel number or were trained on cell-painting style datasets rather than tissue. The goal was a pretrained backbone that accepts arbitrary marker panels, including unseen markers, and produces useful features at cell, niche, region and patient scale.

## 2. Core idea

Make the tokenizer channel-agnostic. Each marker channel is cut into 16×16 tokens and embedded by the same convolution, so a token's content says nothing about which marker it came from; marker identity is added as a non-learnable sinusoidal code indexed by a marker ID, and location as a learnable position embedding. The Transformer then attends over all (location, marker) tokens. Because neither the embedding weights nor the marker codes are tied to a fixed panel, the model can take any number, order and type of markers, and a new marker just gets an unused index.

The second idea is to stop depending on segmentation: features from small patches matched to cell size (32×32 px, 16 µm) or larger tiles can be used directly for phenotyping, region classification and retrieval, analogous to how H&E pathology works on tiles.

## 3. Method

### 3.1 Overview

```text
multiplex patch X (H×W×M) ──► split each channel into P×P tokens (P=16)
     token x_i^j ──► shared conv embed ──► + sinusoidal marker code m_j + learnable position φ_i
     N×M tokens + CLS ──► ViT-S (12 blocks)
outputs:
     CLS embedding                      (image-level feature)
     mean over locations per marker     (M marker-specific features, concatenated M·D)
     per-location tokens concatenated   (token-level features)
```

### 3.2 Pretraining data and sampling

Every marker was manually checked against vendor or Human Protein Atlas references and bad channels removed; visible defects (folds, blur, saturation) were masked. Images were tiled at 256×256 with 50% overlap. Because tissue–platform combinations are very imbalanced, the data are split into 23 subsets and sampled hierarchically (subset first, then patch). Each training image contributes three channels: a nuclear stain, so the model can tell empty space from marker-negative cells, and two random protein markers, to keep memory bounded. Augmentation: random 224 crop, flips, 90° rotations; markers are z-normalised with dataset-wide statistics.

### 3.3 Objective

Standard DINOv2: cross-entropy between student and EMA-teacher CLS predictions on two augmented views, plus masked image modelling where spatial regions are masked across all marker channels and the student predicts the teacher's patch tokens.

### 3.4 Ablations

Marker encoding gives the largest gain (up to 37.4 points of balanced accuracy on cHL). 4×4 tokens beat 16×16, but 16×16 with 50% overlap matches them. Marker-specific embeddings work much better than the CLS embedding for cell phenotyping. Performance plateaus around 100k–125k iterations.

## 4. Results

Baselines are DINOv2 (natural images), UNI (H&E) and CA-MAE (channel-agnostic MAE on cell-painting images). For cell phenotyping, each cell is a 64×64 crop centred on the nucleus, masked to the Mesmer segmentation, and evaluated by linear probing.

| Task | Setting | Main result |
|---|---|---|
| Cell phenotyping, linear probe | cHL (16 classes, 134k cells), DLBCL-1 and DLBCL-2 (9 classes, 361k and 1.1M cells), CODEX | Balanced accuracy 0.736 / 0.740 / 0.797 vs best baseline 0.621 (DINOv2) / 0.508 (UNI) / 0.551 (UNI) |
| Cross-cohort transfer | Train on one DLBCL cohort, test on the other | 0.790 and 0.751 vs best baseline 0.565 and 0.516 |
| Few-shot | 100 cells per class | KRONOS with 100 cells beats baselines trained with 1,000 |
| Human-guided, within image | DLBCL-1, 1 / 20 labelled cells per class | 0.398 / 0.753; baselines stay near chance (~0.13) |
| Zero-shot clustering | K-means, ARI | 0.319 (cHL), 0.259, 0.288; best of all models but absolute values modest |
| Segmentation-free patch phenotyping | DLBCL-1, 32×32 patches labelled by majority class | 0.551–0.718 vs mean-marker-intensity baseline 0.470–0.689 |
| Region classification | Prostate cancer, tumour vs non-tumour, 3 channels | AUC 0.91 vs 0.68 for marker intensity |
| Artifact detection | DLBCL-1, DAPI only, 3 classes | Precision 0.98 vs 0.74 |
| Case stratification | CRC Crohn's-like reaction vs diffuse inflammation, cluster-distribution kNN | 0.758 at K=8 vs 0.656–0.695 |
| Response prediction | ccRCC, CTCL-B, CTCL-P (mean-pooled patch features + PCA) | AUC 0.790 / 0.650 / 0.590 vs UNI 0.672 / 0.575 / 0.355 |
| Retrieval | Cell top-1 accuracy, patch RMSE of cell-type composition, case EBV status | cHL top-1 0.507 vs 0.322; DLBCL-2 patch top-1 RMSE 10.21 vs 14.42 (UNI); case accuracy 0.823 |

The gap over RGB foundation models is large and consistent, which supports the claim that multiplex imaging needs its own backbone rather than reusing histology models. Caveats: the strongest benchmarks are all CODEX lymphoma cohorts; patient-level cohorts are tiny (14–28 patients), so the response-prediction AUCs have wide intervals; some comparisons (region, artifact, patch phenotyping) are against a simple mean-intensity baseline rather than against other learned models; and DINOv2 and UNI are applied channel by channel, which is not how they were trained.

## 5. Related work

- **[DINOv2](https://arxiv.org/abs/2304.07193) / [UNI](https://doi.org/10.1038/s41591-024-02857-3)**: KRONOS reuses the DINOv2 training recipe and the pathology-scale pretraining approach of UNI, changing only the tokenizer and data to fit multiplex images.
- **[CA-MAE](https://doi.org/10.1109/CVPR52733.2024.01117)**: an earlier channel-agnostic ViT trained with masked autoencoding on cell-painting data; KRONOS differs by adding explicit marker encodings, using DINOv2 and training on tissue.
- **[SQUALL](squall.md)**: works on H&E plus spatial transcriptomics rather than multiplex protein images, but faces the same heterogeneity problem (12 platforms, varying resolution) and solves it differently: by mapping every platform onto one image-aligned grid with a fixed gene vocabulary, instead of a panel-agnostic channel tokenizer.
- **[STPath](stpath.md)** and **[OmiCLIP](omiclip.md)**: the H&E/transcriptomics counterparts; they link morphology to RNA, whereas KRONOS stays within one imaging modality.

## 6. Limitations and open questions

- Only fluorescence platforms are covered; ion-based imaging (IMC, MIBI) is excluded and may need architectural changes.
- Pretraining sees only three channels at a time, while inference often uses 50+ markers; how attention behaves at panel sizes far beyond pretraining is not analysed directly.
- Marker identity is just an index into a sinusoidal table, so the model has no prior knowledge of what a marker is (unlike protein-language-model marker embeddings); how well a truly unseen marker is handled at inference is claimed but not explicitly benchmarked in the main text.
- Marker-specific features are concatenated (M·D dimensions), which needs PCA for large panels and makes features panel-dependent across cohorts.
- The released inference code exposes an optional token-overlap setting; the main text does not state clearly which token configuration produced the reported benchmark numbers.
