---
node: scTranslator
status: done
filled: 2026-12-14
---

# scTranslator

> scTranslator treats RNA-to-protein inference as machine translation: a Performer encoder reads the transcriptome as gene-ID-tagged expression tokens, a non-autoregressive decoder outputs the abundance of whichever proteins are queried, and the model is pretrained first on bulk RNA–protein pairs and then on 2.4 million CITE-seq cells, so it can infer missing single-cell proteomes with few or no labelled cells.

| At a glance | |
|---|---|
| Architecture | Transformer encoder–decoder with FAVOR+ (Performer) attention: 2 encoder and 2 decoder layers, d_model 128, 8 heads; an MLP converts the 20,000-token encoder output to the 1,000-token decoder length; 117M parameters |
| Input | Up to 20,000 genes per cell or sample, each token = linear projection of the per-cell min–max-scaled value + re-indexed gene positional encoding (GPE, a learnable lookup over 75,500 NCBI genes plus 10,000 reserved slots); decoder queries: up to 1,000 protein IDs via the same GPE |
| Objective | Supervised regression of protein abundance with MSE |
| Parameters | 117M |
| Training data | Stage 1: 18,227 bulk samples from 72 datasets (TCGA, CPTAC, CCLE, MSKCC; 31 cancer types). Stage 2: 2,405,115 cells from 10 CITE-seq datasets. About 1 month on 32 GPUs |

## 1. Problem and motivation

Only about 40–60% of protein abundance variation is explained by mRNA levels even in bulk data, and at single-cell level the gap widens, so scRNA-seq is a weak proxy for proteins, which are the main drivers of cell behaviour. Single-cell proteomics (CITE-seq, REAP-seq and similar) is limited in coverage, throughput and sensitivity, suffers from batch effects and is costly. Computational RNA-to-protein prediction exists (cTP-net, sciPENN, and cross-modal tools such as Seurat, BABEL, MultiVI), but these are trained per dataset, depend on manual feature engineering, struggle with sparsity and generalise poorly. In particular they assume fixed, aligned gene and protein panels. The authors wanted a large pretrained generative model that maps transcriptome to proteome across technologies, tissues and diseases and supports downstream analysis.

## 2. Core idea

- **Translation with ID-keyed tokens.** Each expression value is tagged with an embedding of its gene's identity rather than relying on its position in a fixed vector. On the decoder side, protein "positions" are the embeddings of whichever protein IDs the user queries. The model is therefore align-free: any measured gene set can be input and any protein, including intracellular ones, can be requested. Gene IDs are re-indexed from the large raw NCBI ID range to a compact table, assigning similar genes nearby indices, and 10,000 slots are reserved for genes added during fine-tuning.
- **Staged pretraining from bulk to single cell.** Bulk proteogenomics (tumours and cell lines, whose protein measurements include intracellular proteins) gives a large supervised corpus for the general RNA→protein mapping. Continued training on paired single-cell data adapts it to cell-level noise and surface-protein panels. Downstream use is zero-shot or with fine-tuning on as few as 20 cells.
- **Efficiency choices for long sequences.** FAVOR+ linear attention handles 20,000 input tokens, and the decoder predicts all proteins in one forward pass. There is no causal mask, because protein order has no meaning.

## 3. Method

### 3.1 Overview

```text
RNA profile (≤ 20,000 genes, scaled per cell; true zeros → 1e-8, padding → 0)
   token_i = Linear(value_i) + GPE(gene_id_i)
        │
Encoder: 2 × [FAVOR+ multi-head attention + FFN]          → 20,000 × 128
        │
MLP over the sequence axis (length conversion)            → 1,000 × 128
        │  + GPE(protein_id_j) for the queried proteins
Decoder: 2 × [FAVOR+ attention + FFN], non-autoregressive → abundance of p_1..p_M
        │
loss: MSE against measured proteins

stage 1: bulk RNA–protein pairs → stage 2: single-cell CITE-seq pairs
stage 3: inference on new scRNA-seq, zero-shot or after fine-tuning
```

### 3.2 Input representation

RNA and protein counts are min–max scaled within each cell to the range [1e-8, 1], so a genuine zero is distinguishable from the zero used for padding. No feature selection or dimensionality reduction is applied. The expression value goes through a linear layer and is summed with the GPE vector. The GPE table covers all 75,500 officially certified NCBI genes, re-indexed to avoid an embedding table sized to the raw maximum ID of about 1.26 million, with a vocabulary of 85,500. An ablation that shuffles the re-indexed IDs (random GPE) lowers performance on all five benchmark datasets.

### 3.3 Training

- **Stage 1:** 90% of the 18,227 bulk samples, learning rate 2e-4, batch size 8, 200 epochs, Adam.
- **Stage 2:** continual training on 2,405,115 cells from 10 CITE-seq datasets (blood, bone marrow, brain, liver; healthy donors and COVID-19, tuberculosis, MIS-C, epilepsy, obesity), stopped once cosine similarity between predicted and observed proteins exceeded 0.85. The training split of benchmark dataset 1 (a 161,764-cell, 224-antibody PBMC CITE-seq set) is part of this corpus.
- **Stage 3:** fine-tune on a subset of the target dataset if paired proteins exist, otherwise predict directly.

### 3.4 Downstream readouts

- **Attention-based interactions:** attention matrices summed over all cells give gene–gene (encoder), protein–protein (decoder) and gene→protein (cross) relevance; top genes are tested for enrichment.
- **Perturbation:** fine-tune on unperturbed control cells only, then feed the measured RNA of perturbed cells and compare predicted protein shifts with the measured Perturb-CITE-seq proteins.
- **Pseudo-protein quantification:** predicted proteins are used for clustering, batch correction and, zero-shot, as an extra modality for classifying tumour versus normal origin.

## 4. Results

Benchmarks use five paired datasets: dataset 1, PBMC CITE-seq (224 proteins); dataset 2, REAP-seq PBMC (44); dataset 3, CBMC CITE-seq (13); dataset 4, lung DC CITE-seq (81 proteins, 1,254 cells); dataset 5, brain myeloid CITE-seq (262). Baselines are cTP-net and sciPENN (RNA→protein methods) plus MultiVI, Seurat, BABEL, CMAE, scMM and scMoGNN, tuned where defaults performed badly. Each comparison is repeated over 10 random splits.

| Task | Setting | Main result |
|---|---|---|
| Pretraining fit | Held-out samples at the end of each stage | Bulk: cosine similarity > 0.98, MSE < 6e-3; single cell: cosine > 0.87, MSE < 9e-3, with similar train and test scores; CD45 and its isoforms (RA, RB, RO) predicted well |
| Per-protein predictability | Cosine per protein | Ranges 0.16–0.89; about half of proteins exceed 0.7; well-predicted proteins enrich for signalling receptor activity, poorly predicted ones for immune response regulation |
| Pretraining ablation | Few-shot on five datasets: bulk + single cell vs bulk only vs none | Full pretraining best on all datasets; bulk-only beats no pretraining on all but dataset 4 |
| Pretraining data size | 10k to 2M samples | Big gain from 10k to 200k; gains continue to 1M and then flatten |
| Few-shot | 20 training cells (Seurat given 30) | Best on all metrics; cosine 6.6% (dataset 3) to 80.7% (dataset 4) above Seurat; 20 cells reach 80–95% of the performance obtained with 90% of the data |
| Aligned | 90/10 split, matching genes and proteins | Almost always first or second; margin smaller than few-shot |
| Unaligned | Genes and proteins shuffled and subsampled, so train and test panels differ | PCC 0.915, 0.793, 0.952, 0.917, 0.878 on the five datasets; half of the baselines stay below 0.3 |
| Training from scratch | scTranslator without pretraining | Competitive with or better than baselines in aligned and unaligned modes, but loses to cTP-net and sciPENN on three datasets in few-shot |
| Independent validation | Leave-one-type-out with 20 fine-tuning cells; ECCITE-seq PBMCs, mouse CITE-seq, spatial CITE-seq, NEAT-seq | PBMCs: cosine and PCC about 0.7 or above leaving out cell types, > 0.8 leaving out batches or time points, above cTP-net and sciPENN; mouse data (pretraining is human only): about 0.7–0.8, best correlations but not always lowest error; spatial CITE-seq: consistently above baselines; NEAT-seq nuclear proteins: pretrained clearly better than scratch |
| Perturbation | Perturb-CITE-seq (melanoma + TILs), fine-tuned on controls only; knockouts of STAT1, JAK1, JAK2, IFNGR1, IFNGR2 | Cosine and PCC with measured perturbed proteins well above 0.8; STAT1 loss lowers HLA-ABC, CD274, CD47 and raises CD9, CD59, CD58, matching the original study |
| Interactions | Attention on PBMC data | Top-attention genes enrich for regulation of cellular processes and response to stimulus; TF and PPI neighbourhoods partly supported by literature and STRING |
| Clustering and batch | Predicted vs observed proteins vs RNA on dataset 1 | Predicted proteins give the best ARI, AMI and ASW and better batch mixing; observed CD4 T cell clusters split by donor merge |
| Pan-cancer cell origin | Zero-shot prediction of 14,000 proteins for 65,698 tumour-infiltrating myeloid cells | RNA + predicted protein beats RNA alone on accuracy, F1 and precision for tumour vs normal origin |

What to remember: an ID-keyed encoder–decoder makes protein prediction panel-agnostic, which shows most clearly in the unaligned and few-shot settings where fixed-panel baselines break down. Bulk proteogenomics turns out to be useful pretraining data for a single-cell task, especially for intracellular proteins. Points to read with caution:

- The clustering and batch-correction analysis uses dataset 1, whose training portion was in the stage-2 corpus.
- The perturbation evaluation reports similarity to measured proteins but no baseline such as the unperturbed prediction, and cosine similarity over six proteins can be high even with a weak perturbation signal.
- Batch "correction" by predicted proteins may partly reflect smoothing towards cell-type averages.
- Attention-derived regulatory links have not been experimentally validated.

## 5. Related work

- **[scBERT](scbert.md)**: from the same group; scTranslator reuses its Performer attention and identity-based gene embeddings for long gene sequences but replaces the classification head with a protein decoder and learns its gene embedding from scratch instead of using gene2vec.
- **[cTP-net](https://doi.org/10.1038/s41467-020-14391-0) / [sciPENN](https://doi.org/10.1038/s42256-022-00545-w)**: the dedicated RNA→protein predictors scTranslator benchmarks against. They work on fixed panels per dataset, which is exactly what the GPE design avoids.
- **[scLinguist](sclinguist.md)**: a later RNA→protein foundation model in the same "translation" spirit that treats scTranslator as a predecessor and baseline.
- **[scGPT](scgpt.md), [scFoundation](scfoundation.md)**: transcriptome foundation models trained by masked modelling within one modality; scTranslator is instead trained end to end on a supervised cross-modal objective.

## 6. Limitations and open questions

- The authors acknowledge that zero-shot predictions depend on how well the training data cover the target context, and that attention-derived regulatory relationships need wet-lab confirmation.
- The model is shallow (two layers each side, 128-d); much of the parameter budget sits in the embeddings and the MLP that converts length from a fixed 20,000 to a fixed 1,000. How variable-length inputs and queries interact with this fixed-size MLP, and whether input order matters, is not discussed.
- The GPE ablation shows that re-indexing "similar genes to nearby IDs" helps compared with shuffled IDs. For a learnable lookup table this is surprising, and the mechanism (initialisation, or the order-sensitive MLP) is not explained.
- Supervision is MSE on per-cell min–max-scaled values, so outputs are relative within a cell's panel. How protein scales are made comparable across antibody panels, bulk proteomics and nuclear-protein assays is not addressed.
- Single-cell pretraining data are CITE-seq surface panels plus bulk tumour and cell-line proteomics. The 14,000-protein zero-shot predictions for intracellular proteins in single cells cannot be checked directly; they are judged only through a downstream classification gain.
