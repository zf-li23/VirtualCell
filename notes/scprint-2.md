---
node: scPRINT-2
status: done
filled: 2026-12-14
---

# scPRINT-2

> The successor to scPRINT, built by first running an "additive benchmark" of 42 models that toggle one design choice at a time, then combining the winners into a small (20M active parameters) encoder–compressor–decoder model trained on a 350-million-cell, 16-organism corpus, with neighbour-aware inputs, compressed cell tokens and generative decoding.

| At a glance | |
|---|---|
| Architecture | Bidirectional transformer encoder (Flash-Attention-3, grouped-query attention) → XPressor compressor that turns gene outputs into a set of class-specific cell tokens (each regularised by a VAE) → decoder that cross-attends from gene identity/location to the cell tokens |
| Input | Gene tokens = ESM3 protein embedding with a trainable adapter + genomic location + expression of the cell; a GNN encodes the expression of 0–6 nearest-neighbour cells into each gene token; up to 3,200 genes in pretraining, variable context |
| Objective | Denoising (~70% of counts removed) with a ZiNB+MSE reconstruction loss, ontology-graph-aware hierarchical classification of nine label classes, bottleneck reconstruction from cell tokens, KL on VAE cell tokens, and a dissimilarity loss between cell tokens |
| Parameters | 20M active |
| Training data | scPRINT-2 corpus: >350M cells from CELLxGENE, Tahoe-100M and scBasecount (20,000 reprocessed GEO datasets), 16 organisms, ~400,000 genes, 25 TB |

## 1. Problem and motivation

Many single-cell foundation models exist, but each was studied in isolation with its own benchmark, and independent evaluations often found them weaker than simple baselines. Which design choices actually matter (masking vs denoising, binning vs continuous values, loss functions, gene tokens, attention type, data) was unknown. The authors also wanted to push generalisation to unseen organisms and modalities, which requires a far more diverse corpus than the 20–50M cells most models use.

## 2. Core idea

1. **An additive benchmark before building the model.** Starting from a 20M-parameter base model trained on curated CELLxGENE human and mouse data (20 epochs, six seeds), each of 42 runs changes one component, and all are scored on the same "gymnasium" of tasks: scIB embedding quality, cell type accuracy, denoising, and gene network recovery. The results guide the final model.
2. **Cell-level structure in the architecture.** XPressor compresses gene embeddings into a few cell tokens and decodes them back, which makes the model generative at the cell level: expression can be regenerated for any requested genes, including ones absent from the input, and cell tokens can be swapped (e.g. replacing the organism token) for counterfactual generation.
3. **Diversity and quality over raw size.** A 350M-cell multi-organism corpus is used with cluster-weighted sampling (cell states without labels), sampling biased toward cells with more detected genes, meta-cells and neighbour-aware encoding, so that the model sees high-quality, diverse profiles.

## 3. Method

### 3.1 Overview

```text
cell + k nearest neighbours (0–6, expression or spatial)
   │  downsample ~70% of counts; variable context (≤3,200 genes)
   ▼
gene token = ESM3+adapter(gene) + PE(location) + GNN(expr of cell & neighbours)
   ▼
transformer encoder (FlashAttention-3, GQA)
   ▼
XPressor: gene outputs ──► latent cell tokens [general][cell type][disease][organism]...
   │       each through a VAE (KL) ; dissimilarity loss between tokens
   ├── cell tokens ──► hierarchical classifiers (cell type, disease, assay, age, tissue,
   │                    ethnicity, sex, cell culture, organism)
   └── decoder: query = ESM3(gene) + PE(location), cross-attend to cell tokens
                ──► ZiNB(μ, θ, π) for all genes (incl. dropped ones) ──► ZiNB+MSE loss
```

### 3.2 What the additive benchmark found

- Denoising beats masking as a pretraining task; un-normalised input beats normalised input; adding classification helps slightly.
- ESM-based gene tokens are much better than learned-from-scratch tokens; genomic location speeds convergence; an adapter that fine-tunes ESM3 embeddings during training improves gene network inference without hurting other metrics.
- MSE outperforms ZiNB on average but loses the ability to model zero inflation; ZiNB+MSE is the compromise.
- A GNN neighbour encoder improves denoising but initially lowers embedding and classification (mitigated with longer training); meta-cells and variable context help most metrics.
- Criss-cross attention (a sub-quadratic latent-token scheme) speeds training without loss, but is not used in the final model because gene networks cannot yet be read from it.
- Training only on Tahoe-100M sharply degrades performance (low depth and diversity); adding all datasets to CELLxGENE did not change benchmark scores, which the authors read as a limitation of the benchmark rather than proof that diversity is useless.

### 3.3 Hierarchical classification over the ontology graph

scPRINT-1 predicted only leaf labels and aggregated logits upward. scPRINT-2 uses the whole ontology graph so that a wrong but related prediction (inhibitory vs olfactory neuron) is penalised less than an unrelated one (fibroblast). At inference, logits can be smoothed over neighbours or averaged per cluster, and low-confidence or disagreeing cells can be mapped to a parent label or "unknown".

### 3.4 XPressor fine-tuning (XPEFT)

Only the XPressor layers are fine-tuned, with an added MMD loss across batches, for parameter-efficient adaptation to batch correction and expert labels.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot annotation | Open Problems live benchmark (Nov 2025) | Average 75% vs scPRINT-1 47% and other zero-shot foundation models 40–60%; with XPEFT, best of all supervised and unsupervised methods listed; Scimilarity-KNN slightly better on the two human datasets it could run |
| Unseen organisms | Cat and tiger lung (not in training), ~500 possible leaf labels | 42.2% zero-shot accuracy, where two expert annotations agree only 55.3%; cluster-level logit averaging +12%; XPEFT 95% |
| Context length | Smart-seq v4 dataset (~6,000 genes/cell), 200 → 8,000 genes | Accuracy rises with context beyond the 3,200 genes seen in pretraining |
| Denoising | Nine datasets of varying quality | Better than scPRINT-1 and MAGIC overall, especially on low- and mid-quality datasets |
| Unseen modality | Xenium melanoma (5,000-gene panel) vs matched 10x v3 via Tangram | Denoised profiles correlate >30% better with 10x than raw Xenium; imputing 5,000 10x-only genes by decoding from cell tokens scores as high as denoised measured genes |
| Batch correction | Open Problems | Best zero-shot method (gain due to the VAE cell tokens); best overall after XPEFT with MMD |
| Cross-organism integration | Cat and tiger | scIB 0.44 (general embedding) and 0.49 (cell type embedding) vs PCA 0.37; 0.60 after XPEFT, behind SATURN and scGEN |
| Counterfactual generation | Mouse → human by swapping the organism token; male → female | Wasserstein-2 distance to real target decreases (male→female 1,076 → 938); top DE genes overlap real human-vs-mouse DE with 58% enrichment over random |
| Gene networks | Nine human cell types; six ground truths incl. cellmap (AP-MS) and a structure-based human interactome | Higher or similar odds ratio for top-K edges than scPRINT-1, but no AUPRC gain; ground truths overlap only ~1–4% |

The key takeaway is the benchmark itself: many popular design choices have small or inconsistent effects, while gene tokens from protein language models, denoising, data quality and augmentation matter. The second takeaway is that the authors increasingly distrust the benchmarks: cluster-level labels, gameable batch metrics and contradictory gene network ground truths limit what any score can show.

Cautions: the additive benchmark stops each run at 20 epochs on a small model, so components that converge slowly (GNN encoder, VAE tokens) are under-rated; many headline numbers come from the authors' own pipeline; only the small model is released and evaluated.

## 5. Related work

- **[scPRINT](scprint.md)**: the direct predecessor (same group); scPRINT-2 keeps ESM gene tokens, genomic location, denoising, ZiNB decoding and hierarchical classification, and adds XPressor, VAE cell tokens, neighbour encoding, ESM3 adaptation and a much larger corpus. scPRINT-2 is about five times smaller but better on every benchmark tested.
- **[scGPT](scgpt.md)** and **[Geneformer](geneformer.md)**: representatives of masking with binned or ranked inputs, the choices the additive benchmark finds inferior to denoising with continuous values.
- **[CellPLM](cellplm.md)**: also uses neighbouring cells as context, but as tokens in a cell-level transformer; scPRINT-2 instead folds neighbours into each gene token through a GNN.
- **[UCE](uce.md)**: origin of protein-embedding gene tokens that make cross-species transfer possible; UCE was the only other foundation model that ran on every Open Problems dataset.

## 6. Limitations and open questions

- Only the 20M-parameter version is available; scaling the final recipe is untested, and Scimilarity (100M) still edges it on some human datasets.
- Disease predictions inherit dataset-level labels: an immune-rich lesion in the Xenium sample was labelled cancer even though most cells were non-malignant immune cells.
- Classification does not recover organism or ethnicity relationships reliably, possibly due to tissue representation biases.
- Criss-cross attention, the most efficient attention variant, is incompatible with attention-based gene network extraction, so the final model keeps quadratic attention.
- Gene network gains are limited to top-K odds ratios; the ground truths disagree so much that it is unclear what a correct network should look like.
- The paper does not give a single compact specification of the final model's layers and widths in the main text; component details are spread across methods and supplementary material.
