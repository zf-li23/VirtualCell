---
node: SQUALL
status: done
filled: 2026-12-14
---

# SQUALL

> A 555M-parameter masked multimodal Transformer trained on 1.93 billion spatially aligned H&E–transcriptomics spots/bins, where each grid position shows either its image pixels or its binarized gene profile (complementary masking), so that the model learns to fill in each modality from the other and can later profile 15,757 genes from H&E alone.

| At a glance | |
|---|---|
| Architecture | Mixture-of-modality-experts (MoME) Transformer: shared attention, modality-specific feed-forward experts in shallow layers and shared feed-forward in deep fusion layers; shallow modality-specific decoders |
| Input | 224×224 H&E tile paired with a 56×56 grid of binarized expression over 15,757 human–mouse one-to-one orthologs; resolution-scaled absolute and relative positional encodings |
| Objective | Complementary masked reconstruction: at each grid cell either the image patch or the molecular unit is visible, and the masked one is reconstructed |
| Parameters | 555M |
| Training data | histMol: 3,446 sections, 33 tissues, 12 platforms (Visium, ST, Visium HD, Stereo-seq, Seq-Scope, OpenST, Nova-ST and others), human, mouse and xenograft; 6.4M low-resolution spots and 1.92B high-resolution bins (~0.7M tiles); two-stage training on 32 H100 |

## 1. Problem and motivation

Pathology foundation models learn from images alone or from image–text pairs, so they are not optimised to encode the molecular programs behind local morphology. Existing H&E–ST models are trained on a few hundred to a thousand slides, mostly Visium, at one resolution. The authors wanted to learn the morphology–expression correspondence at much larger scale and across resolutions from 55 µm spots down to 2 µm bins, and to get two things out of one pretraining run: joint H&E+ST embeddings for spatial analysis, and an H&E-only encoder (with a transcriptomics decoder) for virtual expression profiling and clinical prediction from routine slides.

## 2. Core idea

Treat paired H&E and ST as one spatial grid and mask complementarily. For every grid cell the model sees either the small image patch or the gene-detection vector, never both, and reconstructs the hidden half. This forces cross-modal prediction at every location while keeping the input length fixed. Setting the molecular masking ratio to 100% at inference turns the same network into an H&E→expression predictor with no fine-tuning.

Two simplifications make the scale feasible. Expression is binarized (detected or not), justified by the near-perfect correlation between library size and detected genes in sparse ST data (mean r = 0.98) and by its robustness to depth and platform count scales. Low-resolution spots are expanded onto a regular sub-spot grid by nearest-neighbour pseudo-labelling, and high-resolution bins are texture-mapped onto image pixels, so every platform becomes the same image-aligned grid tensor.

## 3. Method

### 3.1 Overview

```text
H&E tile 224×224×3  ──► 56×56 grid of 4×4-px patches ──► conv projection ─┐
binarized ST 56×56×15,757 ─────────────────────────────► linear projection ┤
complementary mask M: per cell keep image OR genes                        │
   + absolute position f_abs(res · coord)                                 ▼
MoME Transformer:  shallow layers [shared attention + image-FFN | gene-FFN]
                   deep layers    [shared attention + shared FFN]
   attention bias  f_rel(res · Δcoord)
                                   ▼
image decoder (masked pixels)    transcriptomics decoder (masked gene detection)

Inference: H&E only + all genes masked ──► virtual expression for 15,757 genes
           H&E + ST                     ──► joint tile / spot embeddings (CLS or token average)
           H&E encoder CLS per tile     ──► ABMIL ──► survival / therapy resistance
```

### 3.2 histMol corpus and preprocessing

Only sections with H&E and ST from the same section are kept. Images are white-balanced against background pixels. Low-resolution data (histMol-low, below 20×) are interpolated onto a regular grid by nearest neighbour; linear and cubic interpolation produced checkerboard artefacts. High-resolution data (histMol-high, 20×) are texture-mapped so bin boundaries line up with image pixels, checked against Human Protein Atlas IHC for MUC2 and IGHG1. Genes are restricted to 15,757 one-to-one human–mouse orthologs.

### 3.3 Architecture

Image tokens come from a lightweight convolution over each patch, molecular tokens from a linear projection of the binary gene vector. Physical resolution enters both the absolute position embedding and the relative attention bias, so 55 µm spots and 2 µm bins share one coordinate system. Shallow layers route tokens to modality-specific feed-forward experts; deeper layers switch to shared feed-forward layers for fusion, in the VLMo/BEiT-3 style.

### 3.4 Two-stage pretraining

Stage 1 trains from scratch on histMol-low to learn tissue-scale morphology–molecule relationships; stage 2 continues on histMol-high for cell-scale correspondence. Ablations by slide-level ABMIL tissue classification show that combined absolute + relative position encoding with explicit resolution works best, larger models and longer training help, adding mouse tissue and non-Visium platforms helps, stain normalization slightly hurts, and stage-wise training beats either stage alone.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Virtual profiling, controlled | Comparators trained on SPATCH Visium HD, tested on Xenium 5K; 4,421 shared genes; SQUALL frozen | Mean gene PCC 0.50, AUC 0.63; task-specific models 0.36 / 0.55, pathology FMs 0.23 / 0.55, multimodal embedding models (OmiCLIP, Multi-Embed) 0.33 / 0.52 |
| Virtual profiling, pretrained models | 117 new Visium sections, 9 cancer cohorts, 14,766 genes; zero-shot | Significantly higher PCC and AUC than OmiCLIP and STPath in every cohort, though lower on lymphomas and meningioma |
| Virtual profiling, Visium HD | New sections, 15,757 genes | Beats Virchow, PLIP, UNI (fine-tuned by 5-fold CV), OmiCLIP and STPath |
| vs H&E→protein models | ROSIE (34 markers), GigaTIME (10 markers), Visium HD transcripts as reference | Generally higher spatial concordance at 224 and 448 px scales |
| Spatially aware clustering | 44 annotated sections, 8 tissues | Higher ARI/NMI/AMI than Scanpy Leiden, UNI features, SpatialGlue, MISO, OmiCLIP, STPath |
| Blinded pathologist reading | 16 unseen sections (mouse breast, human thyroid), 5 pathologists | SQUALL clusters preferred in head-to-head comparisons and best mean opinion score |
| Biological case studies | Breast cancer trajectory (230k Visium spots, 111 sections); ovarian Visium HD (52 patients) | DCIS→invasive→metaplastic pseudotime, reproduced in a 100 µm ST cohort; recurrence-enriched tumour-adaptive immune-excluded region with NF-κB programs |
| Survival from H&E encoder only | TCGA-CESC + in-house CGODC-OV, 5-fold CV | C-index 0.61 vs UNI 0.53, PLIP 0.56, Virchow 0.56; on TCGA-OV, Virchow better (0.63) |
| Platinum resistance | Two ovarian cohorts | Higher F1 than Virchow, PLIP, UNI |

The most notable claim is that the image encoder, trained on only ~0.7 million paired tiles, gives better survival features than pathology models trained on hundreds of millions of images, suggesting that molecular supervision is a more efficient signal than more images. The strongest evidence is the zero-shot virtual profiling on 117 Visium sections collected after all compared models were released. Caveats stated by the authors: several biological analyses (clustering, trajectory, ovarian region) use sections seen during masked pretraining; performance drops for under-represented cancers and poorly stained slides; the outcome-prediction gains are modest in absolute C-index and reverse on TCGA-OV.

## 5. Related work

- **[STPath](stpath.md)**: the main zero-shot H&E→ST comparator; STPath regresses log expression with a slide-level spot Transformer on a frozen Gigapath, whereas SQUALL learns its own image encoder at sub-spot resolution with binary targets and wins on new Visium and Visium HD cohorts and on clustering.
- **[STORM](storm.md)**: shares the mixture-of-modality-experts fusion design and masked multimodal objective, but STORM fuses embeddings from existing spot encoders over 5×5 spot windows, while SQUALL works directly on pixels and gene vectors at grid level.
- **[OmiCLIP](omiclip.md)**: the contrastive alternative; its retrieval-based expression prediction and embeddings are consistently weaker baselines here.
- **[ROSIE](https://doi.org/10.1038/s41467-025-62346-0) / [GigaTIME](https://doi.org/10.1016/j.cell.2025.11.016)**: H&E→protein models; SQUALL reaches comparable or better concordance on matched markers while covering far more genes.

## 6. Limitations and open questions

- Binarized expression discards quantitative variation; predictions are best read as detection probabilities, and how they relate to expression magnitude is not analysed in the main text.
- Tile-level modelling (224 px) does not capture long-range tissue interactions; ST also covers only selected regions rather than whole slides.
- Nearest-neighbour pseudo-labelling of low-resolution spots creates artificial sub-spot labels; the model may learn the spot footprint rather than true sub-spot variation in stage 1.
- The exact layer counts, hidden size, masking ratio and per-stage hyperparameters are deferred to supplementary tables not covered here.
- Comparisons to pathology foundation models for virtual profiling require training their heads on a different platform (Visium HD → Xenium), which disadvantages them relative to a model pretrained on many platforms.
