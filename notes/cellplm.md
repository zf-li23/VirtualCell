---
node: CellPLM
status: done
filled: 2026-12-14
---

# CellPLM

> A pretrained "cell language model" that flips the usual analogy: cells are tokens and a tissue sample is the sentence, so masked gene expression in one cell is recovered using the other cells around it, with spatial transcriptomics providing positions and a Gaussian-mixture latent prior adding regularisation.

| At a glance | |
|---|---|
| Architecture | Gene-embedding aggregator → linear-complexity transformer encoder (Flowformer) over cells → Gaussian-mixture latent space → batch-aware MLP decoder |
| Input | One token per cell: expression-weighted sum of learned gene embeddings (log1p, library-size normalised) + 2D sinusoidal positional encoding for spatial cells (a shared learned vector for scRNA-seq cells) |
| Objective | Cell-level masked language modelling: mask part of the genes in selected cells, reconstruct with MSE inside a denoising variational lower bound with a Gaussian-mixture prior |
| Parameters | over 80M (85M in the ablation table) |
| Training data | More than 9M scRNA-seq cells and 2M spatial (SRT) cells; pretrained in under 24 hours on 8 V100 16GB GPUs |

## 1. Problem and motivation

Earlier single-cell pretrained models (scBERT, xTrimoGene, scGPT, Geneformer, tGPT) treat genes as words and cells as sentences, and learn only the conditional distribution of a gene given other genes in the same cell. The authors point to three mismatches with language: expression profiles are bags of genes, not sequences; relations between cells (shared lineage, cell–cell communication) matter more than relations between sentences; and single-cell data are far smaller and noisier than text corpora, with dropout and strong batch effects. CellPLM is designed around those three points.

## 2. Core idea

1. **Cells as tokens.** The model estimates the distribution of a masked entry X(i,j) conditioned on unmasked genes in cell i *and* unmasked genes in other cells of the same sample. A transformer over a whole tissue sample (up to ~10k cells, hence a linear-attention variant) lets neighbouring or similar cells inform denoising and representation.
2. **Spatial data as a source of cell–cell structure.** Spatially resolved transcriptomics (SRT) supplies cell coordinates, which enter as 2D sinusoidal positional encodings, so the model can learn microenvironment relations; scRNA-seq cells share one learned positional vector to keep the two data types in one model.
3. **Gaussian-mixture prior as inductive bias.** Instead of the isotropic Gaussian prior of scVI-style VAEs, which can wash out cluster structure, the latent space uses a mixture of Gaussians, intended to keep distinct functional cell groups separate while regularising against limited, noisy data.

## 3. Method

### 3.1 Overview

```text
tissue sample / FOV: N cells × k genes  (log1p normalised, part of genes masked in some cells)
   │  per cell: E_i = Σ_j X_ij · h_j   (sparse aggregation of gene embeddings)
   │  + P_i  (2D sinusoidal PE for SRT; shared learned vector for scRNA-seq)
   ▼
Flowformer encoder over the N cell tokens  (cell–cell attention)
   ▼
Gaussian-mixture latent space  z_i  (cluster variable y_i)
   ▼
batch-aware decoder: MLP(z_i, batch embedding of sample/FOV) ──► reconstructed expression
```

### 3.2 Cell-level masking and the objective

Some cells in the batch are chosen, and a fraction of the genes within them (not the whole cell) are masked. Because gene panels differ widely between platforms (about 1,000 genes for SRT up to 30,000 for scRNA-seq), masking and the reconstruction loss are applied only to genes measured in that dataset. The loss is a denoising variational lower bound with three terms: reconstruction (estimated as MSE on masked entries), a conditional prior KL between the posterior of z and the Gaussian component chosen by y, and a prior term on y. Training uses the reparameterisation trick.

### 3.3 Batch-aware decoder

The decoder reconstructs each cell independently, since tissue context is already in z. It also receives a learned embedding of the sample (or FOV) label, following scVI, so batch information can be explained by the decoder rather than stored in the latent space. For downstream tasks that output expression, the batch embedding is set to a mixture of all pretraining batches; otherwise the decoder is replaced by a task head and the whole model is fine-tuned.

### 3.4 Downstream adaptation

- Denoising and spatial imputation reuse the pretrained decoder and the same loss; imputation fine-tunes on a query SRT dataset together with a reference scRNA-seq dataset from the same tissue.
- Cell type annotation adds a classification head.
- Perturbation prediction sets the input of perturbed genes to −100 and replaces the decoder with a simple MLP.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot embedding | Li et al. 2020 dataset (not in pretraining), vs PCA, Geneformer, scGPT | Highest ARI/NMI for cell type clustering (figure reports CellPLM ARI 0.836, NMI 0.818) and good patient mixing; inference on 48,082 cells far faster than gene-token models (paper claims over 100×) |
| scRNA-seq denoising | PBMC 5K and Jurkat with simulated dropout | Fine-tuned CellPLM best on RMSE and MAE on both (PBMC 5K RMSE 0.725 vs DCA 0.775, scVI 0.777); zero-shot beats 6 of 8 baselines |
| Spatial imputation | Lung2 and Liver2 (MERSCOPE), held-out genes | Fine-tuned Corr 0.318 / 0.328 vs best baseline SpaGE 0.227 / 0.253; training from scratch hardly converges (Corr 0.058 / 0.024) |
| Cell type annotation | MS and hPancreas | F1 0.803 on MS vs scGPT 0.729; F1 0.753 on hPancreas vs scGPT 0.735 (baseline numbers for scGPT/scBERT/TOSICA copied from the scGPT paper) |
| Perturbation (appendix) | Adamson; Norman one- and two-gene | Lowest RMSE vs GEARS and scGen in all settings (shown only as a figure) |
| Ablation (appendix) | Annotation and spatial imputation | Replacing the mixture prior with a plain Gaussian hurts most, worse than no latent distribution; replacing the transformer with an MLP hurts spatial imputation much more than annotation |

The finding most worth remembering is the ablation pattern: cell–cell attention clearly helps when spatial context exists (imputation), while on dissociated scRNA-seq annotation the gain from the transformer is small. The choice of prior also matters more than having a probabilistic latent at all.

Cautions: the zero-shot clustering comparison uses a single dataset; annotation baselines for the pretrained models are taken from another paper rather than rerun; the perturbation results are only plotted, without a comparison to scGPT on the same split.

## 5. Related work

- **[scGPT](scgpt.md)**: the main gene-as-token contrast. CellPLM keeps a masked-reconstruction objective but moves attention from genes within a cell to cells within a sample, and gains large speed-ups because a cell is one token.
- **[Geneformer](geneformer.md)**: another gene-token baseline (rank-based); used in the zero-shot and speed comparisons.
- **[scVI](https://doi.org/10.1038/s41592-018-0229-2)**: source of the batch-aware decoder idea and the VAE framing; CellPLM replaces its isotropic prior with a Gaussian mixture.
- **[Nicheformer](nicheformer.md)**: a later model that also pretrains jointly on dissociated and spatial data, but keeps genes as tokens within each cell, the opposite choice for bringing in tissue context.

## 6. Limitations and open questions

- For dissociated scRNA-seq, which "sentence" a cell belongs to is the sample, and there are no positions; it is unclear how much meaningful cell–cell signal the encoder can extract there versus simple batch-level smoothing, and the ablation suggests the benefit is small for annotation.
- Cell tokens are expression-weighted sums of gene embeddings, so gene–gene interactions inside a cell are modelled only weakly; gene-level outputs (perturbation, GRN) depend on the decoder.
- Inference results depend on which cells are batched together; the paper does not analyse sensitivity to sample composition or size.
- The 9M scRNA-seq pretraining set is smaller than scGPT's 33M, and model-size or data-size scaling is not studied.
- The paper does not explain in the main text how cells are grouped into sequences when a scRNA-seq sample is larger than the encoder can handle.
