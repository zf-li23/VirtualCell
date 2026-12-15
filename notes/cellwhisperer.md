---
node: CellWhisperer
status: done
filled: 2026-12-14
---

# CellWhisperer

> A CLIP-style joint embedding of transcriptomes (Geneformer) and LLM-curated text (BioBERT), trained on about 1.08M GEO samples and CELLxGENE pseudo-bulks, feeds a LLaVA-style Mistral 7B chat model, so users can search, annotate and talk about cells in natural language inside the CELLxGENE Explorer.

| At a glance | |
|---|---|
| Architecture | Two models. Embedding model: frozen Geneformer (transcriptome) + fine-tuned BioBERT (text), each with an MLP adapter into a shared 2,048-d space (CLIP / LiT). Chat model: Mistral 7B with a 2-layer adapter that maps one transcriptome embedding to 8 LLM token embeddings (LLaVA) |
| Input | Bulk RNA-seq or (pseudo-bulk / single-cell) scRNA-seq profile, top 2,048 genes ranked by expression; free-text queries or questions |
| Objective | InfoNCE contrastive loss between transcriptomes and textual annotations; then autoregressive answer generation on transcriptome-grounded conversations |
| Parameters | Chat model on Mistral 7B with a 2-layer adapter; embedding model on frozen Geneformer + fine-tuned BioBERT; adapter sizes not reported |
| Training data | 1,082,413 transcriptome-text pairs (705,430 GEO / ARCHS4 samples + 376,983 CELLxGENE Census pseudo-bulks from 257 studies); 106,610 training conversations; text curation about 5,000 A100 GPU hours, embedding training under 24 h on one A100, chat fine-tuning 3 h on four A100s |

## 1. Problem and motivation

Interpreting scRNA-seq data needs both bioinformatics skills and domain knowledge: clustering, annotation, differential expression, gene set analysis, each with its own tools and syntax. Single-cell foundation models promise general capabilities but still have to be driven by code. The authors want a proof of concept for exploring single-cell data in plain English: search for cells by description, get automatic cluster labels, and ask follow-up questions about selected cells, with answers grounded in the actual expression data.

## 2. Core idea

Two pieces borrowed from vision-language models. First, a CLIP model that places transcriptomes and their descriptions in one space; free-text queries then score every cell (the "CellWhisperer score"), which directly gives zero-shot annotation and search. Second, a LLaVA-style chat model that receives the transcriptome embedding as a few soft tokens, so a general LLM can talk about a cell while seeing its expression state.

The other key ingredient is the training data. Instead of only using CELLxGENE's structured metadata columns, the authors mine GEO (over 20,000 studies, uniformly reprocessed by ARCHS4) and use an LLM (Mixtral 8x7B) to turn each sample's messy metadata, study design and abstract into a concise biological description. Single-cell data enter as pseudo-bulk profiles per metadata group, so bulk and single-cell data share one training set.

## 3. Method

### 3.1 Overview

```text
GEO samples (ARCHS4) + CELLxGENE pseudo-bulks ─ metadata + abstracts ─ Mixtral 8x7B ─► concise text annotation
transcriptome ─ top 2,048 ranked genes ─► Geneformer (frozen) ─ MLP adapter ─┐
text annotation ─ ≤128 WordPiece tokens ─► BioBERT (fine-tuned) ─ MLP adapter ─┴─► 2,048-d joint space (InfoNCE)
  ├─ query text · cell embeddings = CellWhisperer score ─► search, zero-shot labels, cluster annotation
  └─ cell (or averaged cluster) embedding ─ 2-layer adapter ─► 8 soft tokens ─► Mistral 7B ─► chat answer
CELLxGENE Explorer: chat box routes "show me ..." to search, other questions about selected cells to chat
```

### 3.2 Training data curation

GEO: 722,425 ARCHS4 human transcriptomes, filtered to 705,430 (removing low-gene samples and overlap with the evaluation set); metadata fetched through Entrez. CELLxGENE Census: 19.7M cells from 257 studies grouped by cell-level metadata into 376,983 pseudo-bulks. Mixtral 8x7B (quantised) summarises each sample's metadata with an engineered prompt (role play, pre-action reasoning, few-shot examples). The evaluation "Human Diseases" set is processed with a different pipeline and a different LLM (GPT-4) to mimic real-world shift.

### 3.3 Embedding model

Following LiT, Geneformer stays frozen (its outputs are cached) while BioBERT and both adapters are trained. Training uses batch size 512 for 16 epochs: adapters only for the first 3% of steps, then BioBERT is unfrozen with a second warm-up and cosine decay. Hyperparameters are chosen on text retrieval in a deduplicated Human Diseases set. scGPT, UCE and BioGPT were tested as substitutes with similar results. For zero-shot classification each label is written as a sentence ("A sample of <cell type> from a healthy individual"), dot products are softmaxed over labels, and AUROC is averaged.

### 3.4 Chat model

Training conversations (106,610) are generated from a density-balanced subsample: 10,000 "simple" (fixed question, annotation as answer), 10,000 "detailed" and 5,000 "complex" (GPT-4), and 81,610 multi-turn "conversational" (Mixtral), each conditioned on the top 50 dataset-normalised genes, top 50 GSVA gene sets and the text annotation. Stage 1 trains only the adapter on 1.08M simple QA pairs with the LLM frozen; stage 2 fine-tunes Mistral and the adapter on the conversations. In the web tool the top 50 genes are also added to the prompt, which helped slightly.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Transcriptome-text retrieval | Held-out validation | Mean AUROC 0.927 |
| Zero-shot cell type | Tabula Sapiens, 20 common types / all 177 types | AUROC 0.94 / 0.91 (accuracy lower for 177 types); errors mainly between related types (monocytes vs classical monocytes, T cell subsets) |
| Zero-shot cell type | ImmGen bulk, Asian Immune Diversity Atlas, pancreas meta-analysis | AUROC above 0.99, above 0.99, 0.89; better than marker-based CellAssign and on par with Geneformer, scGPT and UCE fine-tuned for cell type prediction |
| Zero-shot disease / tissue | Human Diseases (14,112 GEO samples, 229 disease subtypes); tissue in Tabula Sapiens / Human Diseases | Disease AUROC 0.82; tissue AUROC 0.75 / 0.87 |
| Integration | Tabula Sapiens scIB-style benchmark | Multimodal training improves Geneformer and scGPT embeddings but not UCE; Geneformer-based CellWhisperer best overall |
| Gene set concepts | 8,812 gene set names used as queries vs GSVA enrichment | Clear positive correlation, without seeing gene sets in training |
| Organ marker discovery | 95,092 embryonic cells (days 3 to 38), query = organ name | Overlap with fetal atlas markers (median odds ratio 3.3); at least 10 new markers per organ supported by PubMed co-mentions |
| Chat grounding | 200 held-out QA pairs; perplexity with matched vs 30 mismatched embeddings | Matched transcriptome preferred in 90% of cases; lower perplexity than Mistral 7B and Llama 3.3 70B given top-50-gene lists |

The most useful result is that zero-shot annotation from a text query reaches the level of fine-tuned single-cell foundation models on several datasets, and that bulk GEO data with LLM-written annotations is a viable large source of transcriptome-text pairs. The chat evaluation is weaker: it relies on perplexity over held-out generated conversations rather than on expert-graded answers, and the colon case study is a qualitative demonstration. The comparison with fine-tuned foundation models needs LLM-based mapping between label vocabularies, which may favour or penalise particular models.

## 5. Related work

- **[LangCell](langcell.md)**: the closest single-cell CLIP analogue (Geneformer + PubMedBERT with contrastive and matching losses on CELLxGENE cells with ontology text); CellWhisperer differs in using GEO bulk data with LLM-curated descriptions, pseudo-bulk training and an attached chat model.
- **[Cell2Sentence](cell2sentence.md)** / **[C2S-Scale](c2s-scale.md)**: the alternative route of feeding gene-name text to an LLM; the authors note this needs an expensive LLM pass per cell, while CellWhisperer scores millions of cells with a cheap embedding model.
- **[InstructCell](instructcell.md)** and **[scMMGPT](scmmgpt.md)**: also connect a cell encoder to a language model for instruction following and generation; CellWhisperer's chat model only reads cells (soft tokens) and does not generate expression.
- **[CLIP](https://arxiv.org/abs/2103.00020) / [LiT](https://doi.org/10.1109/CVPR52688.2022.01759) / [LLaVA](https://arxiv.org/abs/2304.08485)**: the vision-language recipes reused almost directly for the embedding and chat parts.

## 6. Limitations and open questions

- The chat model hallucinates, most often overly specific donor details (e.g. age and sex), reflecting such details in the training text; the web tool uses a hidden prompt to suppress them.
- Training text is itself LLM-generated from metadata, so errors of the curation LLM propagate, and biology poorly represented in public repositories is poorly modelled (authors' limitations).
- Single-cell information enters training only as pseudo-bulk averages; how well fine-grained single-cell states are distinguished beyond common cell types is unclear (accuracy drops with 177 Tabula Sapiens types).
- CLIP-style scoring is sensitive to query wording; concordance across rephrasings was good in one dataset, but the authors caution about it.
- There is no expert-graded evaluation of chat answer correctness in the main text, only perplexity-based preference tests and case studies.
