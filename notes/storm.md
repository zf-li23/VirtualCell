---
node: STORM
status: done
filled: 2026-12-14
---

# STORM

> A hierarchical H&E–spatial-transcriptomics foundation model: frozen or lightly tuned spot encoders (H0-mini for images, Novae for expression) feed a mixture-of-modality-experts Transformer over 5×5 spot neighbourhoods, pretrained by masked spot reconstruction, then used for spatial domains, virtual ST from H&E and outcome prediction.

| At a glance | |
|---|---|
| Architecture | Two levels: spot encoders (H0-mini pathology ViT, Novae ST model) → spatial encoder with shared self-attention and modality-specific feed-forward experts, ALiBi positional bias |
| Input | 5×5 window of neighbouring spots, each with an H&E patch embedding and/or a Novae expression embedding |
| Objective | Masked spot modelling: only 5 spots per modality visible in the 25-spot window; lightweight decoders reconstruct masked H&E and ST spots |
| Parameters | not reported (Novae frozen; H0-mini and the spatial encoder are trained) |
| Training data | 1.2 million spots from 632 paired H&E–ST sections, 18 organs, Visium, Visium HD, Xenium and other platforms; 1,000 epochs on 8 H100 |

## 1. Problem and motivation

H&E-to-expression models are usually trained per indication on small datasets, and they treat each spot independently. Pathology foundation models capture morphology but have no molecular supervision, while ST foundation models ignore the image. The authors wanted a single pretrained model that fuses morphology, expression and spatial context, works whether or not ST is available at inference, and can turn routine H&E into "virtual ST" useful for clinical outcome prediction in large cohorts where real ST does not exist.

## 2. Core idea

Do not train modality encoders from scratch; stack a spatial fusion model on top of existing spot-level foundation models. A spot's image embedding (from H0-mini) and its expression embedding (from Novae) become two tokens, and a window of 5×5 spots becomes a "sentence". A Transformer with a shared attention layer but separate feed-forward experts per modality (a VLMo/BEiT-3 style design) aligns the two modalities while keeping modality-specific processing. Masking most spots of both modalities forces the model to infer molecular state from morphology and neighbours, and the same network naturally runs H&E-only by simply dropping ST tokens.

## 3. Method

### 3.1 Overview

```text
5×5 neighbourhood of spots
  H&E patch ──► H0-mini (trainable, layer-wise LR decay) ──► 768-d ─┐
  expression ──► Novae (frozen) ─────────────────────────► 64-d  ─┤ + modality embedding + ALiBi position
                                                                 ▼
             spatial encoder: [shared multi-head self-attention → H&E-FFN | ST-FFN] × L
                                                                 ▼
  pretraining: modality-specific decoders (MLP + 2 Transformer blocks) reconstruct masked spots
  downstream : embeddings → K-means domains | MLP head → expression | cross-attention + ABMIL → outcome
```

### 3.2 Spatial encoder

Tokens are routed to the image or expression feed-forward expert by modality, while self-attention is shared across both. When ST is absent, attention reduces to image-only self-attention, so one network serves multimodal fusion and H&E-only inference. Positions use ALiBi biases instead of learned embeddings.

### 3.3 Pretraining

Spots are "words" and neighbourhoods "sentences". Five spots per modality are visible (one fifth of the window), and decoders reconstruct the rest with a negative log-likelihood loss. To cope with panels ranging from under 500 genes (Xenium) to over 10,000 (Visium), the decoder predicts the union of panels and masks genes not measured in a sample. AdamW, lr 1e-4, batch size 1,024, 1,000 epochs with 40-epoch warmup; Novae is frozen, H0-mini and the spatial encoder are trained.

### 3.4 Downstream use

- **Spatial domains**: embed co-registered 5×5 windows, K-means, compare with pathologist annotations; no training.
- **H&E→ST**: a small MLP head is trained on STORM embeddings with an L1+L2 loss (10 epochs, slide-level 80/20 split).
- **Outcomes**: virtual ST is predicted for 1,196 OncoKB genes over the whole slide; H&E and virtual-ST patch features are compressed with Perceivers, fused by cross-attention and pooled with attention-based MIL into a risk score.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Spatial domain discovery | Visium kidney (3) and lung (5) cancer with annotations | NMI/ARI 0.53/0.40 (KC) and 0.62/0.60 (LC) vs OmiCLIP 0.41/0.32 and 0.58/0.49; others < 0.30/0.20 in KC; also ahead of STAGATE, GraphST, SpaGCN, Novae, scGPT-spatial |
| H&E→ST, 500 HVGs | 8 tumour types, 142 sections, 13 baselines | Highest median PCC in every dataset; colorectal 0.633 vs DeepPT 0.304 and Virchow 0.266; GBM 0.622 vs Virchow 0.487; kidney baselines all < 0.21 |
| Whole-transcriptome, top 500 genes | same | colorectal 0.623 vs Virchow 0.340; kidney 0.426 vs Virchow 0.277, DeepPT 0.170, OmiCLIP 0.097 |
| Under-represented histologies | MOSAIC DLBCL, mesothelioma, ovarian | DLBCL 0.557 vs OmiCLIP 0.357, Virchow 0.345, UNI 0.151; ovarian 0.586 vs 0.447 |
| High-resolution platforms | SPATCH Xenium 5K, Visium HD 8 µm, CosMx 6K | median PCC 0.209 (Xenium, next 0.092), 0.298 (Visium HD, Virchow 0.271), 0.295 / 0.280 (CosMx) |
| Prognosis from H&E + virtual ST | CRC: PLCO → SURGEN; lung: PLCO → NLST; disease-specific survival | C-index 0.701–0.741; NLST 0.710 vs H&E-only 0.630; SURGEN 0.701 vs OmiCLIP 0.472; independent of stage/grade in multivariate Cox (HR 3.32 CRC, 2.38 lung) |

The clearest finding is that pathology foundation models are the strongest baselines for H&E→ST, and adding paired ST pretraining on top of one (H0-mini) still gives large further gains, especially in tissues such as DLBCL where morphology alone is uninformative. Caveats: H&E→ST is fine-tuned on each dataset with a slide-level 80/20 split, so it is not the zero-shot setting used by [STPath](stpath.md); high-resolution platform results come from one or two slides each with a spatial split; virtual ST alone performed about the same as H&E alone for prognosis, so the gain comes from the fusion.

## 5. Related work

- **[Novae](novae.md)**: used as the frozen spot-level expression encoder; STORM adds histology and a spatial fusion layer on top.
- **[OmiCLIP](omiclip.md)**: the main H&E–ST foundation-model baseline; it aligns single spots contrastively, whereas STORM fuses neighbourhoods with masked modelling and wins on domains, expression prediction and prognosis.
- **[STPath](stpath.md)**: contemporaneous slide-level generative H&E→ST model; STPath predicts expression directly over a gene vocabulary zero-shot, STORM predicts through a fine-tuned head on fused embeddings and uses a fixed 5×5 window.
- **[scGPT-spatial](scgpt-spatial.md)**: an expression-only spatial foundation model used as a spatial-domain baseline.

## 6. Limitations and open questions

- The manuscript is a work in progress. The abstract and overview claim immunotherapy response prediction in melanoma, lung, gastroesophageal, kidney, bladder and endometrial cancers and a pan-cancer TCGA prognosis analysis (23 cohorts, 7,245 patients), but the main text available here reports results only for CRC and lung prognosis; the Discussion even mentions "11 independent cohorts with > 2500 patients". The immunotherapy and pan-cancer results could not be verified.
- An ablation study (H&E encoder, ST encoder, spatial encoder, pretraining) is described in Methods, but its results are not reported in the text.
- Spatial context is limited to a 5×5 window (9 neighbours on high-resolution platforms), far smaller than slide-level models.
- Relying on frozen Novae ties the expression side to Novae's gene handling; how much of the gain comes from H0-mini fine-tuning versus spatial fusion is unclear without the ablation numbers.
- The immunotherapy cohorts are private Stanford data.
