---
node: ST-Align
status: done
filled: 2026-12-14
---

# ST-Align

> A CLIP-style image–gene pretraining framework for 10x Visium that aligns histology and expression at two scales — the single spot and its small spatial neighbourhood ("niche") — and adds a cross-scale contrastive loss tying the spot representation to its niche representation.

| At a glance | |
|---|---|
| Architecture | Four encoders: spot image (ResNet-50 trained on ST), niche image (pretrained UNI), spot gene (pretrained scGPT), niche gene (linear + 6-layer transformer); symmetric cross-attention fusion per scale |
| Input | Spot patch (about 28 × 28 px, upsampled to 224) and spot expression; niche = spot + K = 3 nearest spots, with a bounding-box image patch (84–168 px) and mean expression |
| Objective | Symmetric InfoNCE at spot level (image–gene) and niche level (image–gene), plus spot–niche InfoNCE between fused representations; weights 0.4 / 0.3 / 0.3 |
| Parameters | not reported (reuses pretrained UNI and scGPT as encoders) |
| Training data | 1.3M spot image–gene pairs from 573 human 10x Visium slides (STimage-1K4M); 3 A800 GPUs |

## 1. Problem and motivation

Generic multimodal models (CLIP, PLIP) have been adapted to pair spatial transcriptomics images with expression, but the authors identify three mismatches. Spots are usually treated independently, so neighbourhood context is unused. Spot image patches are tiny and unlike the natural or pathology images those encoders were trained on. And a Visium spot's expression is a mixture of several cells, which aligns poorly with the morphology inside one small patch. Pathology foundation models, in turn, are trained for high-resolution tiles and image–text, not image–gene.

## 2. Core idea

Introduce an explicit spot–niche hierarchy into contrastive image–gene learning. Each spot is paired with a niche made of itself and its three nearest spots: the niche image is a larger crop covering all four, and the niche expression is their average. Larger crops give more reliable morphology, and averaging reduces spot-level noise. Alignment is then learned at both scales, and a third loss forces the fused spot representation to agree with the fused niche representation of the same location, so the model ties local detail to tissue context.

A second choice is to mix pretrained and adaptive encoders according to how well existing models fit each input: UNI for niche images (large enough to resemble pathology tiles), scGPT for spot expression, but a ResNet-50 trained on ST for tiny spot images and a new transformer for niche-averaged expression.

## 3. Method

### 3.1 Overview

```text
Visium slide: H&E + spots (coordinate, expression)
     │ K = 3 nearest spots by coordinates
     ├── spot:  28×28 patch ──> AE-Img (ResNet-50) ──> r      expression ──> scGPT ──> u
     └── niche: bounding-box patch ──> UNI ──> e              mean expression ──> AE-Gene ──> t
                     │                                           │
   spot InfoNCE(r, u)            niche InfoNCE(e, t)
                     │                                           │
   cross-attention fusion (image ↔ gene) at each scale ──> h_spot, h_niche
                     │
   spot–niche InfoNCE(h_spot, h_niche)
   L = 0.4·L_spot + 0.3·L_niche + 0.3·L_NS
```

### 3.2 Fusion network

Image and gene embeddings at a given scale attend to each other with symmetric cross-attention, and the two attended outputs are projected and concatenated into a fused vector. This fused vector is what the spot–niche loss compares, and what downstream tasks use.

### 3.3 Pretraining data and splits

From STimage-1K4M, only human 10x Visium samples with at least 50 spots are kept (573 slides). Six DLPFC brain slices are held out entirely for zero-shot spatial domain evaluation; image-to-gene prediction uses an 80/20 patient-level split.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot spatial domain identification | 6 held-out human DLPFC slices, clustering of embeddings, ARI over 5 runs | Mean ARI 0.340 vs CLIP 0.256, PLIP 0.248, scGPT 0.262, scFoundation 0.264; pathology encoders (CTransPath, Prov-GigaPath, Hibou, CONCH) 0.08–0.13 |
| Image-to-gene prediction | Patient-level split, 9 genes (layer markers, laminar, non-laminar) | Overall MSE 0.168 vs CLIP 0.184 and best pathology model 0.185; largest relative gains on non-laminar genes |
| Ablation | Same tasks | UNI only ARI 0.109; scGPT only 0.262; simple concatenation 0.111; without adaptive encoders 0.259; without spot–niche loss 0.162; full 0.340 |

The ablation is informative: removing the cross-scale loss drops ARI from 0.340 to 0.162, below scGPT alone, so the spot–niche coupling, not just multimodality, drives the domain result. Expression-only encoders beat image-only ones by a wide margin on domains, which says DLPFC layers are mainly a molecular signal. The paper is unusually explicit about scope: all training and evaluation are human Visium, domain evaluation is one tissue, and gene prediction covers only nine genes.

## 5. Related work

- **[CLIP](https://arxiv.org/abs/2103.00020) / [PLIP](https://doi.org/10.1038/s41591-023-02504-3)**: the contrastive image–text frameworks ST-Align builds on and compares against (retrained on the same data); ST-Align adds niche-scale views and a cross-scale loss.
- **[UNI](https://doi.org/10.1038/s41591-024-02857-3) / [scGPT](scgpt.md)**: used as pretrained encoders for niche images and spot expression respectively, rather than trained from scratch.
- **[OmiCLIP](omiclip.md)**: another model on the tree that contrastively pairs histology with transcriptomics; ST-Align's distinguishing element is the explicit spot–niche hierarchy.
- **[SpaFoundation](spafoundation.md)**: also targets histology for spatial transcriptomics, but pretrains an image-only encoder and adds expression only at fine-tuning, whereas ST-Align learns both modalities jointly.
- **[Novae](novae.md)**: models neighbourhoods with a graph over many cells and only optionally adds image features; ST-Align's niche is a tiny fixed neighbourhood (K = 3) in a contrastive two-modality setting.

## 6. Limitations and open questions

- Human 10x Visium only; the authors state that cross-tissue, cross-species and cross-technology generalisation is untested.
- K = 3 and the loss weights are fixed by hand without sensitivity analysis; whether larger niches help or oversmooth is open.
- Niche expression is a simple mean of four spots, which may blur boundaries between domains.
- scGPT, trained on single cells, is applied to multi-cell spots; the authors acknowledge the mismatch.
- The gene prediction benchmark has nine genes, and domain identification uses six slices from one dataset, so effect sizes are uncertain.
- No code repository is mentioned in the paper.
