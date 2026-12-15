---
node: CELLama
status: done
filled: 2026-12-14
---

# CELLama

> Write each cell as a short sentence of its top-k expressed genes plus metadata phrases ("tissue of this cell is lung"), embed it with an off-the-shelf sentence transformer (all-MiniLM-L12-v2), and annotate cells by nearest-neighbour search against a reference atlas; the same trick adds spatial niche information for spatial transcriptomics.

| At a glance | |
|---|---|
| Architecture | Pretrained general-purpose sentence transformer (all-MiniLM-L12-v2, 384-d output), used as-is or fine-tuned with cell sentence pairs; kNN on cosine similarity for label transfer |
| Input | "Top genes are G1 G2 ... Gk" (k around 16 to 24, 20 used for pancreas and spatial data) plus optional "[feature] of this cell is [value]" phrases, including nearest-niche cell types for spatial data |
| Objective | None for zero-shot use; optional fine-tuning on sentence pairs labelled by PCA cosine similarity of expression (set to zero when metadata differ) |
| Parameters | no training (uses all-MiniLM-L12-v2); fine-tuning optional |
| Training data | No large-scale training; fine-tuning example uses about 160,000 sentence pairs from a COVID-19 lung dataset |

## 1. Problem and motivation

Single-cell foundation models such as scGPT and Geneformer need extensive training and are not flexible: they embed cells from expression alone, so metadata such as tissue, disease condition, platform or spatial context cannot be incorporated directly, and new "unseen" information requires retraining. In practice, cell typing also requires choosing a suitable reference dataset by hand. CELLama aims for a universal embedding that can map any query to one large multi-tissue atlas and can incorporate arbitrary context through text.

## 2. Core idea

If a cell is text, any context can be appended as more text, and a general-purpose sentence embedding model will place cells with similar top genes and similar context close together. The authors' surprising claim is that a small pretrained sentence transformer, never trained on cells, already has enough knowledge of gene symbols to separate cell types, provided the gene list is short (around 20 genes). Using only ranks of a shared gene set also removes count-scale batch effects, so integration is simply concatenating embeddings. Annotation is reference-based nearest-neighbour transfer, with the distance to the nearest reference cell as an uncertainty or out-of-distribution score.

## 3. Method

### 3.1 Overview

```text
cell expression ─ normalise_total, log1p ─ rank genes ─ top k ─► "Top genes are G1 ... Gk."
  + optional metadata: "Tissue of this cell is pancreas." / niche: nearest neighbour cell types (spatial)
sentence ─► sentence transformer (all-MiniLM-L12-v2; optionally fine-tuned) ─► 384-d embedding
query embeddings ─ kNN (cosine) ─► reference atlas labels ; nearest distance ─► uncertainty
```

### 3.2 Fine-tuning with expression-derived pairs

Optionally, sentences generated from a target dataset are paired; each pair gets a similarity label from cosine similarity of PCA components of highly variable genes, with balanced sampling of top-similar and random pairs, and similarity set to zero when the two cells differ in a chosen metadata field. The sentence transformer is fine-tuned on these pairs with a cosine-similarity loss, so the embedding is aligned to expression structure and separates conditions.

### 3.3 Spatial context

For image-based spatial data (Xenium), sentences use only genes shared by the scRNA-seq reference and the spatial panel, enabling cell type transfer from scRNA-seq to spatial cells. For niche analysis, the cell types of each cell's nearest spatial neighbours are added to its sentence, which splits a cell type into niche-defined subclusters.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Multi-tissue cell typing | Tabula Sapiens 10% subsample; one donor (5 tissues, 57 cell types) as query, others as reference | With tissue metadata, CELLama exceeds scGPT on accuracy, precision and recall; accuracy 78.7% vs 77.7% for Geneformer (which fails zero-shot and needed training on the reference); SingleR 54.2%; without tissue metadata CELLama is comparable to scGPT in accuracy but slightly lower in precision and recall |
| Speed | Same benchmark | Runtime comparable to scGPT and Geneformer; C2S, AIDO.Cell, UCE, TranscriptFormer, scVI and SingleR much slower |
| Cross-platform pancreas mapping | 9 batches, 6 technologies, mapped to the Tabula Sapiens subsample, k = 20 | Clusters by cell type rather than batch; recall 98% for alpha and 88% for beta cells; scGPT under the same general reference gets 28% for beta and under 1% for delta cells |
| Fine-tuning | COVID-19 lung, 18 batches, 15,997 reference / 4,003 query cells | Accuracy 86.7% (fine-tuned) vs 85.9% (original) vs 86.7% (scGPT); precision 61.0 / 54.3 / 54.5%; recall 59.5 / 52.4 / 49.7% |
| Spatial cell typing | Lung cancer scRNA-seq reference to Xenium lung adenocarcinoma (162,254 cells) | Similar maps to TACCO (TACCO finds more rare NK cells); consistent with manual marker-based labels, unlike Tangram |
| Niche subtyping | Xenium fibroblasts with neighbour cell types in the sentence | Fibroblast subclusters tied to T/B-cell, epithelial, myeloid or mast cell neighbourhoods; e.g. SFRP4+ fibroblasts near epithelium |

The main lesson is how far a tiny generic text embedder gets with a 20-gene sentence: it is roughly at scGPT's level for reference-based annotation, is fast, and handles metadata and spatial context with no architectural work. Caveats: the strongest gains depend on adding tissue metadata, which gives the model information the expression-only baselines do not get; most comparisons are single splits on a few datasets; the fine-tuning gain is in precision and recall, not accuracy; and the spatial and niche analyses are qualitative on one sample.

## 5. Related work

- **[GenePT](genept.md)**: GenePT-s also embeds a ranked gene-name sentence with a text embedding model; CELLama uses an open, small sentence transformer, much shorter gene lists, metadata phrases and optional contrastive-style fine-tuning.
- **[Cell2Sentence](cell2sentence.md)** / **[C2S-Scale](c2s-scale.md)**: share the ranked-gene sentence; they train generative LLMs on it, while CELLama argues pretrained embedders already know gene symbols well enough. C2S (160m) is a benchmark baseline here and is much slower.
- **[scELMo](scelmo.md)**: a contemporaneous embedding approach that builds cell vectors from LLM-generated gene descriptions rather than embedding the cell as a sentence.
- **[TissueNarrator](tissuenarrator.md)**: carries the "cells as text" idea further into spatial data by writing whole tissue neighbourhoods as text for a generative LLM, whereas CELLama only appends neighbour cell types to an embedding sentence.

## 6. Limitations and open questions

- Only the top ~20 genes are used, so quantitative and low-expression information is lost; performance is sensitive to k and to which metadata are included (authors' limitations).
- Embeddings cluster strongly by metadata, so wrong or missing metadata create misleading groupings or artificial "missing" clusters (shown as a stress test by the authors).
- There is no decoder, so generative tasks such as perturbation prediction or GRN inference are out of scope.
- Annotation is reference-based; the "zero-shot" label refers only to the embedding model not being trained on the task.
- Why a general sentence transformer separates cell types from 20 gene symbols (memorised co-occurrence in web text, subword patterns of gene names) is not analysed. Data are only available on request.
