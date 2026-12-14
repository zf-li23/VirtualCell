---
node: Atacformer
status: done
filled: 2026-12-14
---

# Atacformer

> Atacformer is a lightweight Transformer that treats genomic intervals from a fixed consensus vocabulary as discrete, position-free tokens and is pretrained with ELECTRA-style replaced-token detection. It produces both cell embeddings and contextualised embeddings of individual regions, works directly from fragment files or bulk BED files, and pairs with Geneformer for RNA–ATAC contrastive alignment (CRAFT).

| At a glance | |
|---|---|
| Architecture | Token embedding + stacked Transformer encoder with no positional encoding. Cell embedding = mean pool of token embeddings |
| Input | Unordered set of a cell's accessible regions, mapped by interval overlap onto an 890,704-region consensus vocabulary; context window 8,192 tokens, randomly subsampled if longer |
| Objective | Replaced-token detection: 45% of tokens swapped for random vocabulary tokens, binary cross-entropy per token |
| Scale | scATAC-seq atlas of 1.2 million cells, about 10 billion tokens, 30 tissues. Exact parameter count not reported in the main text, but presented as much smaller than EpiAgent |

## 1. Problem and motivation

Public repositories hold close to 10,000 scATAC-seq experiments, yet the standard tools (ArchR, SnapATAC2, cisTopic, SCALE, scBasset) are task- and dataset-specific and do not reuse shared knowledge. The first scATAC foundation models, ChromFound and EpiAgent, have limitations in the authors' view: they handle only single-cell matrices (not bulk region sets), they produce cell-level rather than region-level representations, they are large (EpiAgent is quoted at over 1 billion parameters), and they do not offer contrastive integration with scRNA-seq. Atacformer aims to be general, fast and interpretable at the level of individual regions.

## 2. Core idea

- **Regions as words, cells as bags of words.** A cell (or any BED file) is the set of vocabulary regions it overlaps. No count matrix, peak calling or position is needed, only intervals. Tokenisation uses fast Rust interval-overlap tokenizers (gtars), so embeddings can be generated straight from fragment files.
- **ELECTRA instead of masked language modelling.** With an 890k-token vocabulary, MLM needs a huge softmax. Because a cell is an unordered set, MLM also wrongly penalises predicting the right tokens in the "wrong" slots. Replaced-token detection is a per-token binary task that sidesteps both problems.
- **No positional encoding by design**, so the model has to learn co-accessibility relationships from data rather than lean on genomic order.

## 3. Method

### 3.1 Overview

```text
fragments / peaks / BED file
        │ interval overlap with consensus universe (890,704 regions)
        ▼
token set I_c (≤8,192, random subsample)
        │ ELECTRA corruption: each token replaced w.p. 0.45 by a random vocab token
        ▼
token embedding (no positional encoding) → L × Transformer encoder
        │
   ├─ pretraining: per-token head → P(replaced)   (BCE)
   ├─ region embeddings (contextualised, per token)
   └─ cell embedding = mean pool
        │
fine-tuning variants:
   atacformer-ctft : triplet loss on cell types (Luecken2021 PBMC multiome)
   atacformer-bb   : continued ELECTRA pretraining on ~35,000 bulk BED files
   CRAFT           : Atacformer + Geneformer dual encoder, CLIP-style contrastive
                     on ~106,000 multiome cells, plus small RNA decoder
```

### 3.2 Tokenisation and vocabulary

The vocabulary is a consensus "universe" of non-overlapping regions built from the uniformly processed atlas. Any input interval that overlaps a vocabulary region maps to that token. This standardises noisy, dataset-specific peaks into a fixed token set, and the same procedure applies to bulk ATAC, ChIP-seq or DNase BED files.

### 3.3 Fine-tuning

- **Cell-type fine-tuning (ctft)**: an SBERT-style triplet loss (anchor, same-type positive, different-type negative, margin 1.0) on mean-pooled embeddings.
- **CRAFT**: Atacformer and Geneformer, both initialised from pretraining, trained contrastively so paired ATAC and RNA profiles of a cell align in one latent space. A small feedforward decoder then predicts RNA expression from the aligned ATAC embedding.
- **Bulk (bb)**: continued replaced-token pretraining on BEDbase files, then an XGBoost classifier on file embeddings to predict missing cell-line metadata.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Clustering of unseen datasets | 3 PBMC datasets (including one simulated from ENCODE bulk ATAC) and a brain dataset, all excluded from training; ARI/AMI/homogeneity with K-means | atacformer-base is weaker on PBMC. Cell-type fine-tuning raises ARI by about 15% on PBMC. Base beats ctft on brain (ctft was tuned on blood only). CRAFT performs very well across datasets |
| Speed | Clustering runtime vs PCA, SnapATAC2, SCALE, scEmbed, EpiAgent | Among the fastest (second to scEmbed). CRAFT gives the best ARI and highest throughput on PBMC5k. End-to-end from fragments about 80% faster than SnapATAC2/ArchR. Tokenisation plus embedding about 2.5× faster than EpiAgent |
| Context truncation | Vary the number of sampled tokens per cell | Clustering stays robust until severe truncation |
| Bulk BED files | ~10,000 BEDbase files; cell-line imputation with XGBoost | Embeddings cluster by assay and cell line. Imputing missing cell lines reaches F1 0.85 and 86% accuracy across more than 275 cell lines (labels inferred from file descriptions) |
| Region embeddings | Distance to promoter-like (pELS) centroid vs TSS distance | Positive TSS distribution scores vs shuffled controls. Spearman ρ = 0.30 (CD14+ monocytes) and 0.29 (naive B cells) |
| Cryptic promoters (icTSSs) | Distal regions embedded near the pELS centroid | 6.33-fold (monocyte) and 6-fold (B cell) enrichment for cell-type-matched H3K4me3 peaks, empirical p < 0.001 |
| Cross-modal | CRAFT RNA decoder on unseen PBMC5k ATAC | Imputed markers (LYZ, MS4A1, CD3E, GNLY) elevated in the expected lineages (qualitative) |

The most distinctive contribution is region-level output: contextualised embeddings of individual regions let the authors find putative unannotated promoters, something cell-level models cannot do directly. The paper is also a practical engineering result (fragments in, embeddings out, fast). Caveats: clustering benchmarks are mostly PBMC with labels transferred by the authors' own scEmbed pipeline. The base model is not competitive on PBMC without supervised fine-tuning. Batch correction is only assessed visually. ChromFound is left out of the benchmarks because its code was not available. Many results are presented as figures without a full numeric table in the main text.

## 5. Related work

- **[EpiAgent](epiagent.md)**: the main baseline. Both map cells onto a fixed region vocabulary, but EpiAgent orders tokens by TF-IDF, uses rank embeddings and a far larger model. Atacformer uses an unordered set, no positions, and ELECTRA pretraining, and is reported to be faster with comparable visual integration.
- **[ChromFound](chromfound.md)**: the opposite design. It has no vocabulary, uses coordinate embeddings and continuous values, and covers the whole genome with Mamba. Atacformer argues for discrete tokens to gain interpretability at region level.
- **[Geneformer](geneformer.md)**: the RNA encoder in CRAFT. Atacformer adopts its rank-free counterpart for chromatin and joins the two CLIP-style.
- **[scEmbed](https://doi.org/10.1093/nargab/lqae073) / [region2vec](https://doi.org/10.1093/bioinformatics/btab439)** (same group): Word2Vec-style region embeddings that Atacformer extends with a contextual Transformer.

## 6. Limitations and open questions

- The authors note that without positional encoding the model may struggle with tasks needing spatial resolution (such as long-range enhancer–promoter linking). The fixed vocabulary also limits transfer across genome builds and species.
- Multimodal evaluation was limited to well-annotated datasets. Noisy or low-quality settings were not assessed.
- Tokenisation is binary (overlap or no overlap), so fragment counts and region length are discarded.
- Model size (layers, hidden size, parameters) is not given in the main text I read, which makes the efficiency claims against EpiAgent hard to quantify.
- CRAFT's cross-modal ability is shown qualitatively (UMAPs, marker heatmaps). There is no quantitative RNA prediction metric against baselines such as BABEL.
- The paper names the gtars tokenizer and geniml packages but no dedicated Atacformer model repository. Where the model code lives is not stated explicitly.
