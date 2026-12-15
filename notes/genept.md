---
node: GenePT
status: done
filled: 2026-12-14
---

# GenePT

> Skip expression pretraining altogether: embed each gene's NCBI text summary with an OpenAI embedding model, then build cell embeddings either as the expression-weighted average of gene embeddings or as the embedding of a "sentence" of ranked gene names, and show these training-free embeddings rival Geneformer and scGPT on many gene- and cell-level tasks.

| At a glance | |
|---|---|
| Architecture | No new model; frozen GPT-3.5 text embedding model (text-embedding-ada-002), plus simple downstream classifiers (logistic regression, random forest, optional 2-layer MLP fine-tuning) |
| Input | Gene: NCBI Gene summary text (mean 73 words); cell: normalised expression (GenePT-w) or gene names ordered by expression (GenePT-s) |
| Objective | None for the embeddings themselves; downstream tasks use supervised classifiers on top |
| Parameters | no training (uses GPT-3.5 text-embedding-ada-002) |
| Training data | No single-cell training data; about 33,000 genes embedded (plus about 60,000 aliases mapped), 1,536-dimensional embeddings |

## 1. Problem and motivation

Single-cell foundation models (scBERT, Geneformer, scGPT, scFoundation) learn gene and cell representations only from expression data, which requires large curated corpora and expensive pretraining, and ignores the decades of literature that already describe what each gene does. The authors ask whether a much simpler, complementary source of knowledge, LLM embeddings of curated gene descriptions, can capture gene and cell biology well enough to compete.

## 2. Core idea

Gene function is already summarised in text. Embedding a gene's NCBI summary with a strong general-purpose text embedding model gives a vector that encodes its function, pathways and disease associations. Using an embedding model on curated text (rather than asking a chat LLM directly) also reduces hallucination. Cells are then just combinations of genes: either a weighted average of gene vectors using the cell's expression as weights (GenePT-w), or the text embedding of the cell written as gene names ordered by expression (GenePT-s, similar in spirit to Cell2Sentence). Everything is zero-shot with respect to single-cell data, so it costs only API calls.

## 3. Method

### 3.1 Overview

```text
gene list (union of Geneformer + scGPT vocabularies + downstream genes, ~33k)
  └─ NCBI Gene summary text ─► text-embedding-ada-002 ─► gene embedding e_g ∈ R^1536
cell counts ─ normalise to 1e4, log1p ─┬─► GenePT-w: Σ_g x_g · e_g, then L2-normalise
                                       └─► GenePT-s: "GENE_A GENE_B ..." (descending, zeros dropped) ─► ada-002 ─► cell embedding
embeddings ─► logistic regression / random forest / k-means / optional 2-layer MLP fine-tuning
```

### 3.2 Gene and cell embeddings

Gene embeddings come from the NCBI summary after removing hyperlinks and dates. Sensitivity analyses compare inputs (gene name only, name plus summary, full summary card, ChatGPT-written summaries) and other encoders (BioLinkBERT, LLaMA-7B; Gene2vec and Geneformer as expression-based alternatives). GenePT-w uses expression directly but its pooling is a plain weighted mean; GenePT-s keeps only rank information. The authors recommend GenePT-w, which beats GenePT-s on most tasks. For fine-tuning, a two-layer MLP with leaky ReLU is trained on top of GenePT-w embeddings.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Gene functional class | 15 classes from Geneformer, 70/30 split, L2 logistic regression | 96% overall accuracy; errors mainly among lincRNA / lncRNA / processed transcript |
| Gene-gene interaction | GO-derived GGI benchmark (Du et al.), sum of two gene embeddings + LR, ROC-AUC | GenePT 0.80 vs 0.63 to 0.66 for Geneformer, scGPT, Gene2vec; name-only GenePT 0.72; random 0.53 |
| Protein-protein interaction | Lit-BM, HuRI, heart tissue functional network | GenePT best on all three (e.g. 0.70 vs 0.59 for Geneformer on one dataset) |
| Gene properties (5-fold CV AUC) | Dosage sensitivity, bivalent vs non-methylated, bivalent vs Lys4-methylated, long- vs short-range TFs | GenePT + RF 0.92 / 0.92 / 0.95 / 0.64 vs fine-tuned Geneformer 0.91 / 0.93 / 0.88 / 0.74; LLaMA-7B embeddings of the same summaries perform about the same |
| Cell clustering vs annotations | 6 datasets, 9 annotation tasks, k-means ARI / AMI | scGPT best on 5 tasks, GenePT on 4; e.g. pancreas cell type ARI 0.49 (GenePT-w) vs 0.21 (scGPT) vs 0.04 (Geneformer) |
| Disease phenotype | Cardiomyocytes (NF / HCM / DCM, cell level), lupus (patient level); accuracy | Cardiomyocyte 0.68 (GenePT-w) vs 0.67 (scGPT), 0.59 (Geneformer); fine-tuned GenePT-w 0.78. Lupus 0.91 vs 0.91 / 0.89; fine-tuned 0.96 |
| Batch effect | Cardiomyopathy patients, ARI of k-means clusters with patient ID | Raw data 0.33; GenePT-s 0.07, Geneformer 0.01, scGPT 0.01 |

The finding worth remembering is how much of the gene-level benchmark performance can be reached with zero single-cell training: on gene-pair and gene-property tasks literature embeddings beat expression-trained gene embeddings with the same simple classifier. At the cell level the picture is "comparable", not better: GenePT-w roughly ties scGPT, and GenePT-s is weaker. Caveats: the gene-level tasks are built from knowledge that may itself be in NCBI summaries (the authors discuss leakage only in the supplement), Geneformer numbers in Table 1 are copied from its paper and use a different classifier, and pretrained Geneformer/scGPT cell embeddings were used without fine-tuning.

## 5. Related work

- **[Cell2Sentence](cell2sentence.md)**: developed independently at the same time; also writes cells as ranked gene-name sentences, but fine-tunes a generative LLM on them, whereas GenePT-s only embeds the sentence with a frozen model.
- **[scELMo](scelmo.md)**: a direct extension of the same recipe; uses GPT-3.5 to write gene descriptions and embeds them, adds a fine-tuning framework and tests more tasks (perturbation, integration).
- **[CELLama](cellama.md)**: replaces the closed OpenAI embedding with an open sentence-transformer and fine-tunes it on cell sentences, building on the GenePT-s idea.
- **[Gene2vec](https://doi.org/10.1186/s12864-018-5370-x)**: an expression co-occurrence gene embedding used as a baseline; GenePT shows text-derived vectors outperform it on most gene tasks.

## 6. Limitations and open questions

- Gene embeddings are static and context-free: a gene has the same vector in every tissue and cell state, and poorly characterised genes get thin descriptions.
- GenePT-w is a bag-of-genes weighted average and cannot represent gene interactions within a cell; GenePT-s ignores expression magnitudes and relies on a general text model reading long gene lists.
- Results depend on a closed, versioned commercial embedding API, although LLaMA-7B embeddings were shown to be similar on gene tasks.
- Possible leakage between NCBI summaries and gene-level labels is addressed only in the supplementary material, which I did not check.
- Perturbation and other generative tasks are not tested.
