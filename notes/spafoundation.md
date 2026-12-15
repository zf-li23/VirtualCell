---
node: SpaFoundation
status: done
filled: 2026-12-14
---

# SpaFoundation

> A ViT-B/16 vision foundation model pretrained with iBOT (self-distillation + masked image modelling) on 1.84M H&E patches paired with spatial transcriptomics spots, used to predict spatial gene expression, detect tumour and cluster tissue from histology alone.

| At a glance | |
|---|---|
| Architecture | ViT-B/16 teacher–student network (iBOT), about 80M parameters |
| Input | 224 × 224 histology patches centred on spatial transcriptomics spots; 2 global + 10 local crops, masked global crops |
| Objective | Self-distillation on [CLS] tokens across crops + masked image modelling on patch tokens; no gene expression used in pretraining |
| Parameters | about 80M (ViT-B/16) |
| Training data | HEST-1K-3: 1.84M patches from 1,113 samples, 26 organs, Spatial Transcriptomics / Visium / Visium HD / Xenium, human and mouse; 10 epochs on 8 V100s |

## 1. Problem and motivation

Spatial transcriptomics trades off resolution against gene coverage and is expensive, while H&E images are cheap and closely tied to tissue state. Existing image-to-expression methods (HistoGene, His2ST, THItoGene, BLEEP, TRIPLEX, ST-Net) are trained per task and dataset with small CNN or transformer backbones and generalise poorly across organs and platforms. Pathology foundation models such as UNI, CONCH and CHIEF are large and general, but the authors argue they do not transfer directly because whole-slide pathology images differ from the images that accompany spatial transcriptomics. They therefore pretrain an image encoder specifically on the histology patches from spatial transcriptomics slides.

## 2. Core idea

Apply a standard self-supervised vision recipe (iBOT) to a domain-matched corpus: the patches that sit under spatial transcriptomics spots in HEST-1K. Self-distillation between global and local crops teaches high-level tissue semantics robust to scale and orientation; masked image modelling teaches local structure. The resulting encoder is then fine-tuned with a light head for each downstream task, or used zero-shot for clustering. Despite the "spatial transcriptomics" framing, pretraining is image-only: expression enters only during downstream fine-tuning.

## 3. Method

### 3.1 Overview

```text
HEST-1K (minus downstream datasets) ──> 224×224 patches at spots
   │ augment: 2 global crops (32–100%), 10 local crops (5–32%), masked global crops
   ▼
teacher ViT-B/16 (EMA) on global crops        student ViT-B/16 on local + masked global crops
   │                                              │
   └── self-distillation loss on [CLS] ──────────┤
   └── MIM loss on masked patch tokens ──────────┘
   │
downstream: encoder + LayerNorm + linear head
   ├─ gene expression regression (MSE)
   ├─ tumour vs non-tumour classification (BCE)
   └─ zero-shot: features ──> PCA ──> Leiden (spatial clustering)
```

### 3.2 Pretraining

Teacher and student share the ViT-B/16 architecture; the teacher is an exponential moving average of the student. The self-distillation loss is a cross-entropy between teacher and student [CLS] distributions over different crops of the same patch; the MIM loss is a cross-entropy between teacher patch tokens on the unmasked crop and student predictions at masked positions, following BEiT/iBOT. The two losses are weighted and summed. Three datasets used downstream (HER2+, cSCC, HBCIS) are removed from HEST-1K before pretraining.

### 3.3 Downstream adaptation

For expression prediction the whole encoder is fine-tuned (20–25 epochs) with a LayerNorm + linear regressor, using leave-one-patient-out cross-validation. For tumour detection it is fine-tuned for one epoch with a two-layer classifier. For clustering the frozen features are reduced by PCA and clustered with Leiden.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Spot expression prediction | cSCC (12 sections, 4 patients), leave-one-patient-out; top 250 HEGs and top 1,000 HVGs | Higher PCC than HistoGene, His2ST, THItoGene, BLEEP, TRIPLEX on HEGs and in most cases on HVGs; competitive on HER2+ (supplementary) |
| Super-resolution inference | Visium HD breast cancer, train at 16 µm, predict at 8 µm | PCC 0.84 vs ST-Net 0.65 for ERBB2; median PCC 0.19 over top 1,000 HVGs + 2 markers; median 0.60 on top 50 genes |
| Tumour detection | HBCIS, 68 sections / 23 patients, 5 test patients | AUC 0.94, 4.16% and 1.55% above ImageNet ResNet-50 and VGG-16 |
| Zero-shot spatial clustering | HER2+, 8 annotated sections | Median ARI 0.3176 and NMI 0.3761, about 30% above the next best of Scanpy, SpaGCN, stLearn; e.g. H1 ARI 0.4219 |

The most useful observation is that a moderately sized, domain-matched self-supervised image encoder already beats task-specific image-to-expression models. The comparisons, however, omit the most relevant baselines: no pathology foundation model (UNI, CONCH, CHIEF) is compared, even though the motivation is that they do not transfer. Tumour detection is compared only with ImageNet CNNs, and super-resolution only with ST-Net. Absolute performance on genome-wide prediction is low (median PCC 0.19 over HVGs at 8 µm). Clustering baselines use expression (Scanpy, stLearn) or expression + image (SpaGCN), so the comparison mixes modalities.

## 5. Related work

- **[iBOT](https://arxiv.org/abs/2111.07832) / [BEiT](https://arxiv.org/abs/2106.08254)**: SpaFoundation's pretraining is iBOT applied to spatial transcriptomics histology; no architectural changes are described.
- **[UNI](https://doi.org/10.1038/s41591-024-02857-3), [CONCH](https://doi.org/10.1038/s41591-024-02856-4), [CHIEF](https://doi.org/10.1038/s41586-024-07894-z)**: general pathology foundation models that SpaFoundation positions itself against, but does not benchmark.
- **[HistoGene](https://doi.org/10.1101/2021.11.28.470212), [His2ST](https://doi.org/10.1093/bib/bbac297), [BLEEP](https://arxiv.org/abs/2306.01859), [TRIPLEX](https://doi.org/10.1109/CVPR52733.2024.01101), [ST-Net](https://doi.org/10.1038/s41551-020-0578-x)**: task-specific histology-to-expression methods that form the main baselines.
- **[OmiCLIP](omiclip.md)**: another model on the tree linking histology and spatial transcriptomics; it aligns images with expression during pretraining, whereas SpaFoundation pretrains on images only and adds expression at fine-tuning.
- **[Novae](novae.md)**: uses a pathology foundation model (CONCH) as an optional add-on to an expression graph model; SpaFoundation goes the other way, making images the main input.

## 6. Limitations and open questions

- Despite its name, the model never sees expression during pretraining; it is a histology encoder, and whether HEST-1K patches really differ from general pathology data enough to justify a separate model is not tested against UNI/CONCH.
- Most results are image-to-expression on spot-level data from a few cohorts; single-cell-resolution prediction and other organs are untested beyond the Visium HD 8 µm experiment.
- The text reports about 530,000 8 µm spots in one place and about 580,000 in another.
- The ablation study is only in the supplementary information and not described in the main text.
- Gene-level performance varies widely (median 0.19 vs 0.60 on the best 50 genes), so for many genes histology alone may carry little signal.
