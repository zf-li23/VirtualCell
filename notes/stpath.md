---
node: STPath
status: done
filled: 2026-12-14
---

# STPath

> A generative foundation model that predicts spatial gene expression for all spots of a whole-slide H&E image, pretrained by masked expression recovery over spot tokens that fuse a pathology image embedding, partial expression, organ and technology, inside an E(2)-invariant spatial Transformer.

| At a glance | |
|---|---|
| Architecture | 4-layer Transformer (hidden 512, 4 heads) with frame-averaging spatial attention bias; frozen Gigapath patch encoder for spot images |
| Input | One token per spot: Gigapath image feature + linear projection of log1p expression over a 38,984-gene vocabulary (masked for most spots) + organ and technology embeddings; spot coordinates |
| Objective | MSE regression of masked gene expression, with Beta(10,1) masking rate and HVG-biased gene targets |
| Parameters | not reported (frozen Gigapath; a small 4-layer Transformer is trained) |
| Training data | 928 pretraining WSIs (983 after deduplication, 5% held for validation) from HEST-1K and STImage-1k4m; 17 organs; Visium, Visium HD, Xenium and ST |

## 1. Problem and motivation

Existing image-to-ST methods take a pathology foundation model (UNI, Gigapath), extract a feature per spot and train a small prediction head on one organ-specific dataset with one gene panel. Each new organ, panel or protocol needs retraining, and gene coverage is narrow. The authors wanted one pretrained model that predicts any gene, in any of many organs, directly on a new slide without fine-tuning, and that can also use a few measured spots when they exist.

## 2. Core idea

Cast image-to-ST as masked generative modelling at the slide level. Each spot is a token, the whole slide (or a region) is the sequence, and expression is one input track among several. During pretraining most spots have their expression hidden (about 90% on average), so the model must rely on morphology and spatial context, but the visible spots teach it to exploit gene–gene and spot–spot dependencies. At inference the same model works in two modes: no expression at all (pure image-to-ST) or a few prompted spots (in-context imputation).

Two supporting choices make this generalise across slides: a shared gene vocabulary with a linear "bag of gene embeddings" input that accepts any panel, and a geometry-aware attention bias that is invariant to rotation, reflection and translation of the coordinates.

## 3. Method

### 3.1 Overview

```text
WSI ──► spots (image patch, xy, measured expression if any)
  image patch ──► Gigapath (frozen) ──► Linear ─────────────┐
  log1p expression (38,984-d, mostly [MASK]) ──► Linear ────┤ sum ──► spot token
  organ id, technology id ──► embeddings ───────────────────┘
spot tokens + coordinates ──► Transformer with frame-averaged E(2)-invariant spatial bias
                          ──► predicted expression for every gene at every spot (MSE on masked genes)
```

### 3.2 Spot tokens

Expression is placed in a 38,984-gene multi-hot vector (log1p normalised) and projected by a learnable matrix, which is equivalent to an expression-weighted sum of gene embeddings, so slides with different panels share one input space. Organ and sequencing technology are learnable embeddings; the technology embedding is randomly replaced by a padding embedding so the model still works when technology is unknown.

### 3.3 Geometry-aware attention

Relative direction vectors between all spot pairs are projected onto four PCA frames (±u1, ±u2 of the 2D point cloud), encoded, and averaged across frames. The resulting N×N scalar features, which carry distance and orientation, are added as a bias to the attention map. Frame averaging gives E(2) invariance without needing rotation augmentation.

### 3.4 Pretraining schedules

- **Slide sampling**: each step takes a contiguous region of Uniform(64, 1024) spots; training on small regions still generalises to whole slides.
- **Masking**: the masking rate is drawn from Beta(10, 1). Of masked spots, 95% become a learnable [MASK] token and 5% keep half of their genes. The argument: BERT-style 15% masking reduces the task to imputation, while masking everything removes gene–gene information.
- **Gene targets**: the model predicts all genes but the loss covers only measured genes; 80% of steps restrict the loss to HVGs, 20% to all measured genes, to limit the influence of housekeeping genes.

Adam, learning rate 5e-4, gradient clipping 1.0, one slide per instance with batch size 2, early stopping on validation.

## 4. Results

All baselines (UNI, Gigapath, BLEEP, TRIPLEX) are retrained on the same corpus with the same loss, sampling and encoder; HEST-Bench samples are excluded from pretraining and evaluated without fine-tuning.

| Task | Setting | Main result |
|---|---|---|
| Expression prediction | HEST-Bench, 10 cancer datasets, top 50 HVGs | Best mean PCC (first on 8/10) and AMI (first on 9/10); +6.9% PCC over UNI and +14.4% AMI over TRIPLEX; PCC 0.75 on IDC, 0.60 on SKCM, 0.559 on LUNG |
| Validation during pretraining | top 200 HVGs | PCC 0.266 vs TRIPLEX 0.198 |
| Spot imputation with prompts | HEST-Bench datasets with PCC < 0.7 | 5% prompted spots: CCRCC +0.257, HCC 0.104→0.179, PRAD 0.298→0.386; LYMPH_IDC 0.070→0.293 at 20% |
| Spatial clustering | 5 annotated datasets, 42 samples, Leiden on predicted expression | Best AMI/homogeneity on all five; +0.121 over best baseline on human brain layers |
| Biomarker expression | 6 markers on 4 HEST-Bench datasets | +9.3% over next-best; GATA3 and MYBPC1 on IDC PCC > 0.95 |
| Survival (weakly supervised, ABMIL) | MBC, SURGEN, HNSC, LUAD; predicted expression of 14 biomarkers concatenated to image features | Gains in 7/8 cases; +6.1% C-index for UNI, +5.6% for Gigapath; HNSC with UNI 0.665→0.771 |
| Mutation (weakly supervised) | 6 CPTAC cohorts, 8 genes | Gains in 18/24 settings; +5.6% AUC for UNI, +5.0% for Gigapath |
| Mutation (unsupervised) | Variance of predicted biomarker expression across spots as the score | TP53 AUC 0.73 on BRCA and COAD, KRAS 0.66 on COAD, EGFR 0.66 on LUAD |

The main takeaway is that a single pretrained slide-level model beats per-dataset heads under a zero-shot protocol, and the generative formulation adds prompted imputation for free. Caveats: absolute correlations are still low on many datasets (CCRCC, HCC, LYMPH_IDC near zero without prompts); the baselines were reimplemented in the authors' slide-sampling pipeline rather than run with their native protocols; the unsupervised mutation score is a heuristic and AUCs around 0.6–0.7 are modest.

## 5. Related work

- **[OmiCLIP](omiclip.md)**: contrastive image–transcriptome alignment that predicts expression only by similarity-weighted retrieval; STPath instead regresses expression for the full gene vocabulary and can condition on measured spots.
- **[KRONOS](kronos.md)**: the analogous move for spatial proteomics, but as an image-only encoder over multiplex marker channels rather than a cross-modal predictor.
- **[BLEEP](https://arxiv.org/abs/2306.01859) / [TRIPLEX](https://doi.org/10.1109/CVPR52733.2024.01101)**: image-to-ST predictors (contrastive retrieval and multi-resolution supervised) used as baselines; STPath reuses Gigapath features like them but adds pretraining across datasets.
- **[Gigapath](https://doi.org/10.1038/s41586-024-07441-w) / [UNI](https://doi.org/10.1038/s41591-024-02857-3)**: pathology foundation models used as the frozen patch encoder and as baselines with a linear head.

## 6. Limitations and open questions

- Performance depends on how well an organ is represented in pretraining; the authors attribute weak CCRCC results to data scarcity.
- The spot is the unit everywhere: higher-resolution platforms are pooled into pseudo-spots, so cell-level prediction is not addressed.
- Platform heterogeneity is handled only by design choices (shared image encoder, HVG-focused loss, normalised coordinates); there is no explicit analysis of residual technology bias.
- The backbone is small (4 layers, 512 hidden), and the paper does not report a scaling study, so it is unclear whether gains come from pretraining data diversity or from the architecture.
- Prompted spots in the imputation test are a contiguous region grown from the leftmost spot; how the model behaves with scattered measured spots or with a different gene panel at inference is not shown.
