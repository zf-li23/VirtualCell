---
node: SpatialFusion
status: done
filled: 2026-12-14
---

# SpatialFusion

> A lightweight (<300k trainable parameters) niche model that aligns frozen scGPT expression embeddings and frozen UNI H&E embeddings per cell with a multimodal autoencoder, then learns neighbourhood embeddings with a graph masked autoencoder whose latent space is also trained to predict PROGENy pathway activity, so that niches separate by signalling state rather than by cell-type composition alone.

| At a glance | |
|---|---|
| Architecture | Frozen scGPT (expression) and UNI (256×256 H&E patch per cell) → multimodal autoencoder (~280k params) → 2-layer graph convolutional masked autoencoder on a 30-NN spatial graph (~2k params) |
| Input | Per cell: raw counts and an H&E patch centred on the cell; spatial coordinates; PROGENy scores for 10 cancer-relevant pathways as auxiliary targets |
| Objective | mAE: within- and cross-modality reconstruction + latent alignment penalty; GCMAE: masked node-feature reconstruction + pathway-activity regression |
| Parameters | about 280k (multimodal autoencoder) + about 2k (graph autoencoder) trainable, on frozen scGPT and UNI |
| Training data | 51 Xenium samples from HEST-1k, ~11 million cells, 12 tissue types; trains with under 5 MB VRAM |

## 1. Problem and motivation

Niche-detection methods such as NicheCompass and BANKSY work well on one dataset but are not pretrained, need retraining per dataset, and cannot run on H&E alone. Spatial foundation models such as [Nicheformer](nicheformer.md), [scGPT-spatial](scgpt-spatial.md), [Novae](novae.md), [HEIST](heist.md) and [OmiCLIP](omiclip.md) mostly produce single-cell embeddings with limited explicit spatial reasoning, and most are unimodal. None explicitly targets multicellular niches defined by coordinated pathway activity, which is what matters in tumours where malignant cells rewire signalling and remodel their surroundings. The authors wanted a model that outputs neighbourhood-level embeddings at single-cell resolution, fuses morphology and expression, works on H&E-only cohorts, and is cheap enough to run on a laptop.

## 2. Core idea

Reuse large foundation models as frozen feature extractors and train only small fusion and spatial layers on top. The expensive part is a one-time forward pass through scGPT and UNI; the trainable model is tiny, which is what makes it "lightweight" yet still benefits from the batch robustness of the big encoders.

The second idea is a biological prior in the loss: neighbourhoods with the same cell-type mix but different pathway activity should be far apart. Adding a regression head that predicts PROGENy pathway scores from the neighbourhood embedding forces this structure into the latent space.

## 3. Method

### 3.1 Overview

```text
cell i: counts ──► scGPT (frozen) ──► e_RNA ──► encoder_RNA ─┐
        H&E 256×256 ──► UNI (frozen) ──► e_HE ──► encoder_HE ─┤ z_RNA, z_HE (aligned)
                                                             │ decoders: RNA→RNA, HE→HE, RNA→HE, HE→RNA
        joint z = mean(z_RNA, z_HE)   or   H&E-only z = z_HE  │
                                                             ▼
spatial graph (30 nearest neighbours) with node features z
   ──► mask a large fraction of nodes (learnable mask token, noise, dropout)
   ──► 2-layer GCN encoder ──► neighbourhood embedding h_i
        ├─► decoder reconstructs masked node features
        └─► regression head predicts 10 PROGENy pathway scores
h_i ──► Leiden clustering ──► niches
```

### 3.2 Multimodal alignment

Each modality's frozen embedding is standardised per sample and mapped into a shared latent space. Training combines within-modality reconstruction, cross-modality reconstruction (from RNA latent to UNI features and vice versa) and an alignment penalty between paired latents. Against a baseline that trains an MLP on counts and fine-tunes an ImageNet ResNet on patches, this stage raises cell-type balanced accuracy from 0.55 to 0.71 and batch ASW from 0.86 to 0.95.

### 3.3 Pathway-informed graph autoencoder

A GraphMAE-style masked autoencoder with a high node masking ratio learns each cell's neighbourhood representation; with a 30-NN graph and two layers the receptive field is roughly a 2-hop disc. The auxiliary PROGENy regression covers EGFR, androgen, estrogen, JAK–STAT, VEGF, MAPK, PI3K, TGFβ, NFκB and TGFA. It raises the average ridge-regression R² of pathways from the latent space by 5% (2.4–9.4% per pathway).

## 4. Results

Benchmarks recover pathologist-annotated regions with Leiden clustering on each method's embeddings, scored with SDMBench metrics (ARI, NMI, homogeneity, completeness, PAS, CHAOS). Most numbers are only shown in figures; the text reports rankings.

| Task | Setting | Main result |
|---|---|---|
| Niche rediscovery, seen tissue type | Xenium 5K ovarian cancer (unseen sample), zero-shot | Best on every metric except completeness (Δ 0.01–0.02); NicheCompass (trained on this sample) and BANKSY next; other foundation models cluster by cell type and perform near the expression-only Scanpy baseline |
| Ablations | same | Full multimodal model beats no-cross-modality, averaged/concatenated embeddings, RNA-only and H&E-only variants |
| Niche rediscovery | Xenium breast cancer, 300 genes | Zero-shot second to NicheCompass on NMI/HOM/COM, best on spatial coherence; fine-tuned variant close to NicheCompass; resolves DCIS edge vs core niches with different TGFβ activity |
| Unseen tissue | Xenium prostate cancer, ~10k genes | All methods weak (ARI 0–0.21); OmiCLIP image embedding best, SpatialFusion H&E-only second; fine-tuning brings multimodal SpatialFusion level with OmiCLIP |
| Unseen platform | Visium HD lung adenocarcinoma (bin2cell) | Zero-shot best in ARI, HOM and spatial coherence; NicheCompass higher NMI and COM |
| Discovery, CRC Visium HD | 3 tumour + 2 normal-adjacent samples | A niche found only in normal-looking mucosa next to tumours, with secretory/antimicrobial epithelium and higher androgen, lower JAK–STAT; also found from H&E-only embeddings |
| Stage prediction, NSCLC Visium HD | 10 in-house patients, ABMIL, leave-one-out | pT1/2 vs pT3/4: AUC 0.8, balanced accuracy 0.9, F1 0.9 vs raw expression AUC 0.36; attention concentrates on two malignant niches (one PI3K/VEGF-high, one inflammatory EMT-like) |

The useful takeaway is the diagnosis of why spatial foundation models underperform at niche detection: they embed cells, so their clusters follow cell type rather than multicellular context, which is why an expression-only Leiden baseline matches them. Caveats: benchmarks use one annotated sample per setting; NicheCompass has to be trained on the evaluation sample, so comparisons mix zero-shot and transductive settings; the number of clusters is fixed by hand; and the NSCLC stage result rests on 10 patients.

## 5. Related work

- **[OmiCLIP](omiclip.md)**: also fuses H&E and transcriptomics, but contrastively at spot level and without spatial coordinates; its image embeddings are the strongest competitor on unseen prostate tissue, while its embeddings elsewhere tend to cluster contiguous patches.
- **[scGPT](scgpt.md)**: used frozen as the expression encoder; SpatialFusion inherits its batch robustness and biases.
- **[Novae](novae.md)**: closest in spirit, a graph-based spatial foundation model for domain inference; SpatialFusion adds histology and pathway supervision and uses frozen upstream encoders instead of training its own.
- **[NicheCompass](https://www.nature.com/articles/s41588-025-02120-6) / [BANKSY](https://doi.org/10.1038/s41588-024-01664-3)**: the specialist niche methods it is designed to match without per-dataset training.
- **[STORM](storm.md)**: a contemporaneous H&E+ST fusion model with a similar "frozen spot encoders + small spatial fusion" structure, but trained with masked modelling over 5×5 spot windows at much larger scale and aimed at expression prediction and outcomes rather than niche discovery.

## 6. Limitations and open questions

- Pathologist annotations are coarse, morphology-based proxies for niches, which limits what the benchmarks can show.
- The PROGENy pathway set is chosen for cancer relevance, which may bias the latent space toward oncogenic signalling; sensitivity to graph construction and pathway choice is not evaluated.
- Frozen scGPT and UNI cap what the model can represent and pass on their biases.
- Pretraining uses only Xenium data (targeted panels), so how scGPT embeddings of small panels behave across very different panel sizes is a potential confound not analysed.
- Exact latent dimension, masking ratio and loss weights are given only as symbols in the extracted text and could not be read here.
