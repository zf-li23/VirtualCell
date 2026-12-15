---
node: xVERSE
status: done
filled: 2026-12-14
---

# xVERSE

> A non-Transformer generative foundation model for single-cell and imaging-based spatial transcriptomics: a gene-attention encoder pools learned gene embeddings into a batch-invariant cell embedding (enforced by an adversarial batch discriminator), and a decoder outputs per-gene Poisson rates, so the same model embeds cells, imputes unmeasured genes and samples realistic "virtual cells".

| At a glance | |
|---|---|
| Architecture | Gene2Cell encoder (per-gene weights from expression, mask and tissue-specific scalars, refined by a cross-gene mixing block, softmax-pooled over gene embeddings, FiLM-modulated by the panel mask) + dual-stream Poisson decoder (with and without sample effect) |
| Input | log1p expression over a 17,999-gene universe with a measurement mask distinguishing "not expressed" from "not measured"; tissue ID; sample ID (decoder only) |
| Objective | Poisson NLL on measured genes for both decoder streams + gradient-reversal batch discriminator within each cell type + cell-type classification over 29 broad categories |
| Parameters | not reported |
| Training data | ~89 million cells: ~70M droplet sc/snRNA-seq from CELLxGENE Census (64 tissues, 138 disease states) and ~19M imaging spatial cells (Xenium, Xenium Prime, MERFISH, CosMx; 13 tissues) |

## 1. Problem and motivation

Transcriptomic foundation models such as [scGPT](scgpt.md), [Geneformer](geneformer.md) and [Nicheformer](nicheformer.md) borrow language-model architectures and masked-token objectives. The authors argue this imposes an artificial sequence on unordered count data, does not model the count distribution itself, and, as several benchmarks have found, often fails to beat simple task-specific tools for batch correction, imputation or small datasets. They wanted one model that (a) gives zero-shot cell embeddings robust to batch, platform and gene panel, including the small panels of imaging spatial assays, and (b) is a true generative model of whole-transcriptome counts, usable for imputation and for synthesising cells to augment small datasets.

## 2. Core idea

Go back to the scVI-style recipe of an encoder plus a count-likelihood decoder, but scale it to a pan-tissue, cross-platform corpus and make every part panel-aware. The encoder never orders genes: each measured gene gets a scalar weight, weights are softmax-normalised over measured genes only, and the cell embedding is the weighted sum of gene embeddings. Unmeasured genes contribute nothing, so any panel (whole transcriptome, Xenium 5K, a 266-gene panel) maps into the same space. A gradient-reversal discriminator, applied within each cell type so that genuine compositional differences are not removed, pushes sample identity out of the embedding. The decoder predicts a Poisson rate for every gene, which makes imputation and sampling the same operation.

## 3. Method

### 3.1 Overview

```text
cell: log1p(x) over 17,999 genes, measurement mask m, tissue t
  per gene [value, mask, tissue scalar] ──► MLP ──► weight
  weights ──► cross-gene mixing block ──► mask unmeasured ──► softmax α   (α = Gene2Cell score)
  z_pre = Σ_j α_j · E_gene[j]  ──► FiLM(mask pattern) ──► z_bio (cell embedding)
     │                              │
     │ GRL → sample discriminator   │ classifier → 29 cell-type classes
     ▼
decoder: MLP([z_bio, E_gene[j]]) + tissue-gene bias ──► softmax over genes × library size ──► μ_bio
         FiLM(z_bio | sample embedding) ──► same decoder ──► μ_sid  (batch-specific)
loss: Poisson NLL(μ_sid) + λ·Poisson NLL(μ_bio) + λ·batch adversarial + λ·cell-type CE
```

### 3.2 Panel-aware masking

Training masks genes stochastically to mimic spatial panels. Low-coverage cells (<1,000 genes) lose between 10 genes and 20% of detected genes. Otherwise, 90% of the time a random fraction is masked (10–30%, 30–50% or 50–75%), and 10% of the time a real predefined gene panel is applied, with 10–100 genes randomly dropped or 50–3,000 added back. The loss is computed only on physically measured genes.

### 3.3 Dual-stream decoder and virtual cells

μ_bio is a batch-free expression estimate used for imputation; μ_sid adds the sample's effect and is used to synthesise virtual cells that match the technical character of a dataset. A virtual cell is a Poisson draw from a real cell's μ_sid, so synthesis is always seeded by a real cell template.

### 3.4 Fine-tuning

On small downstream datasets the adversarial and cell-type heads are switched off and only the Poisson loss is used. The paper gives practical guidelines: use all cells without a validation split in extreme low-data settings; co-train with a matched scRNA-seq reference for spatial imputation.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot cell embedding | Liver and ALS motor cortex atlases published after data collection; whole transcriptome, Xenium Prime 5K, 377/266-gene panels | Highest cell-type ASW; +17.9% over scGPT on average, +19.4% and +15.8% on restricted panels; +11.4% over Harmony, which other FMs did not beat; 59.7% faster inference than scGPT |
| Gene2Cell scores | 5 breast scRNA-seq samples; CosMx lung imputation | Embeddings from the top 25% genes have higher ASW than the full panel; imputing from the bottom 50% genes drops accuracy by more than 79% |
| Virtual cell fidelity | Fine-tuned on 5 breast samples | HVG-rank correlation +9.2% over scVI; logistic regression real-vs-virtual AUROC ≈ 0.5 for xVERSE vs > 0.7 for scVI |
| Spatial imputation | CosMx NSCLC, top 50 HVGs masked, 4 samples | Lung5: zero-shot 0.413, fine-tuned 0.479 vs SpaGE 0.295–0.412 and gimVI 0.207–0.357 depending on reference; +34.3% over second-best on average |
| Rare-cell clustering | PBMC subsets with 4–10 minority cells out of 60 | Leiden on raw data ARI ≈ 0; after 5 virtual cells per cell, separation much improved, sometimes perfect |
| DEG recall in tiny data | 1% PBMC subsample, 4 dendritic cells | ~0.1 higher recall at fixed precision than copying cells |
| Augmentation for cross-modality prediction | Heart transplant CITE-seq/VDJ; train on stable patients, test on NGD and CAV | ADT MSE −7.2% to −9.1%, PCC +6.3% to +13.2%; B-cell isotype AUROC +>20%; T-cell lineage CE −6.2% to −7.1% |

The most interesting result is the zero-shot embedding comparison: a comparatively simple pooled-embedding encoder with explicit adversarial batch removal beats Transformer foundation models and even Harmony on cell-type separation. Caveats: ASW is the only integration metric reported, so the batch-mixing side of the trade-off is not shown, and the cell-type classification loss during pretraining directly optimises the kind of separation ASW measures; the virtual-cell discriminator is a logistic regression, a weak test of indistinguishability; synthesis and augmentation results all require fine-tuning on the target data; imputation is tested on one CosMx dataset.

## 5. Related work

- **[scVI](https://doi.org/10.1038/s41592-018-0229-2) / [gimVI](https://arxiv.org/abs/1905.02269)**: direct lineage; xVERSE keeps the encoder-plus-count-likelihood design (Poisson instead of negative binomial), adds panel-aware pooling, adversarial batch removal and pan-tissue pretraining, and is compared with scVI for synthesis and gimVI for imputation.
- **[scGPT](scgpt.md)**, **[Geneformer](geneformer.md)**, **[Nicheformer](nicheformer.md)**: the Transformer foundation models xVERSE argues against and outperforms on zero-shot ASW; Nicheformer is the closest in also mixing dissociated and imaging spatial data.
- **[SpatialFusion](spatialfusion.md)**: shares the spatial-transcriptomics setting but works at the niche level with H&E; xVERSE ignores spatial coordinates and histology and models each cell independently.

## 6. Limitations and open questions

- Despite the spatial data in pretraining, the model uses no spatial coordinates or neighbourhoods; "spatial" support means handling small imaging panels.
- Poisson likelihood fits UMI counts; the authors note non-UMI protocols such as Smart-seq fit poorly.
- Pretraining supervision uses LLM-assisted mapping of Cell Ontology labels to 29 broad categories, which may shape the embedding toward those categories.
- Model size, embedding dimension and pretraining duration are not stated in the main text.
- Whether virtual cells add information beyond smoothing the fine-tuned model's posterior, or can hallucinate states absent from the seed cells, is not examined.
