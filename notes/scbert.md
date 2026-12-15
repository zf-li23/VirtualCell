---
node: scBERT
status: done
filled: 2026-12-14
---

# scBERT

> Brings BERT-style pretrain-then-fine-tune to scRNA-seq: a Performer encoder reads every gene of a cell as a token, learns gene-gene context by recovering masked expression on about a million unlabelled PanglaoDB cells, and is then fine-tuned for cell type annotation.

| At a glance | |
|---|---|
| Architecture | Performer encoder (linear-attention Transformer), 6 layers, 10 heads, 200-dim embeddings |
| Input | All genes (over 16,000) in a fixed order, no HVG selection; each token = binned log-normalised expression embedding + gene2vec gene embedding |
| Objective | Pretraining: cross-entropy reconstruction of masked non-zero expression bins. Fine-tuning: cell type classification |
| Parameters | not reported |
| Training data | PanglaoDB: 209 human datasets, 74 tissues, 1,126,580 cells |

## 1. Problem and motivation

The authors group cell type annotation methods into three families and name a weakness for each:

- **Marker-based** (cluster-then-annotate, SCINA, Garnett, scSorter): depend on curated marker lists that carry researcher bias, are unavailable for novel types, and break down when a marker is not uniformly expressed across a cell type.
- **Correlation/reference-based** (Seurat, SingleR, scmap, CellID): sensitive to batch effects between reference and query, and rely on similarity measures that behave poorly on sparse, high-dimensional data.
- **Supervised classifiers** (SciBet, scNym): have limited capacity, so they need HVG selection and PCA first. HVGs vary across batches, are dominated by abundant cell types (missing rare-type genes), ignore interactions between HVGs and non-HVGs, and the selection settings have no consensus.

The goal was a model with enough capacity to take the whole transcriptome, learn gene-gene interactions from large unlabelled data, and transfer that to annotating new user datasets robustly across batches.

## 2. Core idea

Treat a cell as a "sentence" of genes, each carrying an expression level, and apply BERT's recipe. Two design changes make it fit scRNA-seq:

- **Keep every gene.** Standard Transformers were limited to about 512 tokens; scBERT swaps the encoder for Performer, whose kernel-based attention approximation is linear in sequence length, so it can take over 16,000 genes. No HVG selection or dimensionality reduction is done, which keeps gene-level interpretability.
- **Gene identity instead of position.** Shuffling genes does not change a cell's meaning (the authors compare it to TaBERT on tables), so absolute position embeddings are meaningless. Each gene's "position" embedding is its gene2vec vector, learned from bulk co-expression, which acts as a relative embedding injecting prior gene-gene similarity. The expression level is discretised into bins (by analogy with bag-of-words term frequency, which also denoises), embedded, and added to the gene embedding.

Masked reconstruction then forces the model to infer a gene's expression bin from the rest of the cell, which is where the gene-gene interaction knowledge is meant to come from.

## 3. Method

### 3.1 Overview

```text
cell expression vector (log-normalised, size factor 1e4, all genes in fixed order)
        │
        ├─ expression → discrete bin → expression embedding (200-d)
        └─ gene identity → gene2vec embedding (200-d)
        │            element-wise sum
        ▼
  Performer encoder (6 layers × 10 heads, linear attention over >16,000 tokens)
        │
        ├─ pretraining: reconstructor predicts bins of masked non-zero genes
        └─ fine-tuning: 1D conv over each gene's 200-d output → 3-layer MLP → cell type
                        (max probability < 0.5 → "unassigned")
```

### 3.2 Embeddings

- **Expression embedding** plays the role of BERT's token embedding. Log-normalised values are binned into a few discrete levels, each mapped to a 200-dim vector. In the hyperparameter study seven bins worked best: nine bins hurt (less denoising), fewer bins lost expression information. The released scripts default to five value bins plus two extra classes, i.e. seven classes in total.
- **Gene embedding** is gene2vec (200-dim, which also performed best among embedding sizes tried). Because gene2vec is learned from bulk data, it captures general co-expression without single-cell noise and sparsity; the encoder then produces context-dependent "scBERT embeddings", so the same gene gets different representations in different cells.

### 3.3 Pretraining

- Data: PanglaoDB (1,126,580 human cells, 209 datasets, 74 tissues), kept separate from all benchmark data to avoid leakage. Preprocessing is log-normalisation and removal of cells with fewer than 200 expressed genes.
- Masking: only non-zero values are masked and the loss is computed only on them. The authors explain that with zero-inflated input the model would otherwise learn to output zeros. The released code masks 15% of non-zero tokens and replaces 90% of those with a mask token.
- Loss: cross-entropy between true and predicted bins of the masked genes.

### 3.4 Fine-tuning, novel types and interpretation

- The encoder outputs a 200-dim feature per gene; a one-dimensional convolution extracts information from each gene feature, and a three-layer network maps the result to cell type probabilities, trained with cross-entropy on the labelled reference.
- A query cell whose highest probability over all known types is below 0.5 is labelled "unassigned", which serves as novel cell type detection.
- Attention matrices are averaged over all heads and layers; summing the averaged matrix over columns gives one attention score per gene, from which top-attention genes per cell type are ranked and sent to Enrichr.

## 4. Results

Baselines: marker-based SCINA, Garnett, scSorter (with CellMarker lists, no manual curation); correlation-based Seurat v4, SingleR, scmap_cell/cluster, CellID cell/group; ML-based SciBet and scNym. Metrics: accuracy and macro F1.

| Task | Setting | Main result |
|---|---|---|
| Intra-dataset annotation | 5-fold CV on 9 datasets (17 organs/tissues, >50 cell types, >500k cells; Zheng68K, four pancreas sets, MacParland, Tucker heart, COVID-19 lung, HCA 15-organ) | Best accuracy and macro F1 on most datasets; the best-performing competitor changes from dataset to dataset (e.g. scNym and Seurat do poorly on Xin) |
| Zheng68K PBMC | 11 highly similar, imbalanced types | Accuracy 0.759 / F1 0.691 vs best competitor 0.704 / 0.659; CD8+ cytotoxic vs CD8+/CD45RA+ naive T: F1 0.788 vs 0.617 |
| Reference size | 10–90% of Zheng68K as reference | With only 30% of cells, scBERT already beats all other methods |
| Class imbalance | Four Zheng68K types sampled 10,000 / 100 / 10,000 / 100 | Accuracy 0.840, F1 0.826, best of all; SingleR missed all rare CD19+ B cells |
| Cross-cohort | Leave-one-dataset-out on Baron, Muraro, Segerstolpe, Xin (inDrop, CEL-Seq2, SMART-Seq2, SMARTer; 4 islet types) | Accuracy 0.992 vs scNym 0.904, SingleR 0.987, SciBet 0.985, Seurat 0.984 |
| Cross-organ | Oesophagus, rectum, stomach from HCA | On par with competitors |
| Novel cell types | MacParland liver, leave out one of four immune types at a time | Novel-type accuracy 0.329 vs 0.174 (SciBet, scmap_cluster); known-type accuracy 0.942 vs 0.784 / 0.666; CellID_cell found no novel cells |
| Marker deletion | Zheng68K, remove 10–100% of known markers | Even with all markers removed, on par with the best competitor using all genes |
| Interpretability | Muraro islets, top-attention genes | Includes known markers (LOXL4 for alpha, ADCYAP1 for beta) and DE but unreported genes (e.g. SCD5 for beta); top PanglaoDB enrichment term always hits the right cell type; embedding ARI 0.95 vs 0.87 for raw expression |

What to remember: scBERT is the first widely cited demonstration that a single-cell transformer pretrained on unlabelled cells can be fine-tuned into a strong annotator using all genes, with the largest margins on the hardest setting (similar PBMC subtypes in Zheng68K). Points to read with caution: almost all tasks are annotation on classic benchmarks with well-separated reference labels; the cross-cohort gaps among the top methods are small (0.984–0.992 apart from scNym); the novel-type accuracy of 0.329 is better than baselines but still low in absolute terms; and the pretraining ablation and hyperparameter study appear only in Extended Data.

## 5. Related work

- **[BERT](https://doi.org/10.18653/v1/N19-1423) / [Performer](https://arxiv.org/abs/2009.14794)**: scBERT transplants BERT's masked-token pretraining and fine-tuning, using Performer's linear attention to afford full-length gene sequences.
- **[gene2vec](https://doi.org/10.1186/s12864-018-5370-x)**: supplies the gene identity embeddings that replace positional encoding.
- **[Geneformer](geneformer.md)**: a contemporaneous alternative that drops absolute expression values in favour of rank-ordered gene tokens and a much larger corpus (Genecorpus-30M), aiming at general transfer rather than annotation alone.
- **[xTrimoGene](xtrimogene.md)** and **[scFoundation](scfoundation.md)**: keep scBERT's "all genes, value-aware" input but skip attention over zero-expressed genes with an asymmetric encoder-decoder, which is how they scale far beyond scBERT.
- **[scHyena](schyena.md)**: also refuses to drop genes, but replaces Performer with Hyena long convolutions.

## 6. Limitations and open questions

- The authors list three themselves: binning sacrifices expression resolution; prior gene networks are not modelled explicitly (they suggest graph Transformers); and masking only non-zero values wastes most of the sparse data during pretraining.
- About a million pretraining cells is small by later standards, and the fine-tuning head (a convolution plus MLP over a fixed-length gene vector) ties the model to a fixed gene list and order, which is awkward for panels with different genes.
- gene2vec covers a fixed gene set, which bounds what the model can take as input.
- The 0.5 probability threshold for novel types is simple and its calibration across datasets is not studied.
- Whether pretraining, rather than a supervised Performer on all genes, drives the gains rests on one ablation. A later Matters Arising ("Deeper evaluation of a single-cell foundation model") revisited exactly this question and the role of the evaluation setup, and the authors replied; that exchange is outside the paper itself.
- scBERT is evaluated only on annotation; the paper names batch correction, clustering and gene-gene interaction as future work.
