---
node: LangCell
status: done
filled: 2026-12-14
---

# LangCell

> A CLIP/BLIP-style pretraining that aligns a Geneformer cell encoder with a PubMedBERT text encoder on 27.5M cell-description pairs, so that cell types, diseases and other identities can be recognised zero-shot by matching a cell against text descriptions.

| At a glance | |
|---|---|
| Architecture | Dual encoder: cell encoder initialised from Geneformer + text encoder initialised from PubMedBERT, with a cross-attention "multimodal mode" in the text encoder for cell-text matching (BLIP-style) |
| Input | Cell: rank-value encoded gene sequence (expression normalised per cell and by each gene's non-zero median) with a [CLS] token; text: ontology definitions of the cell's metadata from OBO Foundry |
| Objective | Masked gene modeling + cell-cell contrastive (dropout views) + cell-text contrastive + cell-text matching |
| Scale | scLibrary: about 27.5M human 10x cells from CELLxGENE paired with descriptions built from 8 metadata fields; parameter count not given in the main text |

## 1. Problem and motivation

Single-cell pretrained models (scBERT, Geneformer, scGPT, scFoundation) learn gene co-expression by masked modeling on transcriptomes alone. Cell identity (type, disease, pathway activity) is defined by human experts in language, so these models cannot name cell identities without being fine-tuned on labelled data, and they struggle when labels for the target classes do not exist (new subtypes, new diseases). The only earlier text-linked model, BioTranslator, encodes expression with a plain MLP trained on downstream data and does no large-scale single-cell pretraining. LangCell aims to put cell and text in one space during pretraining so that identity knowledge is injected into the cell representation and zero-shot annotation becomes possible.

## 2. Core idea

Treat metadata as distant supervision written in language. Every CELLxGENE cell comes with cell type, tissue, disease and other fields; expanding each into its ontology definition yields a rich textual description, and contrastive plus matching losses pull the cell embedding toward its description. The text side then acts as an open-vocabulary classifier: to annotate, write a description for each candidate class and pick the one that scores highest. Because the text encoder understands definitions rather than class indices, it can score classes never seen as labels during pretraining.

Two practical choices make it work. Both encoders start from strong pretrained checkpoints (Geneformer, PubMedBERT); training from scratch barely reduced the loss in the first 20,000 steps. And pretraining is split into a cheap unimodal stage that improves the cell encoder before the expensive cross-modal stage, which speeds convergence of the second stage.

## 3. Method

### 3.1 Overview

```text
counts ─ normalise by depth ─ divide by gene non-zero median (from pretraining corpus) ─ rank genes ─► [CLS] g1 g2 ... ─► cell encoder f (Geneformer init) ─► z_c
metadata (cell type, stage, tissue, organ, disease, assay, sex, ethnicity) ─ OBO Foundry definitions ─► text t
t ─► text encoder g1 (unimodal, PubMedBERT init) ─► z_t
(z_c, t) ─► text encoder g2 (cross-attention to cell tokens) ─► match prob p_c,t
losses: MGM + C-C (on cell side) | C-T (z_c vs z_t) | CTM (p_c,t, hard negatives)
zero-shot: logits = α·softmax(z_c·z_t over classes) + (1-α)·softmax(g2 matching scores), α = 0.2 by default
```

### 3.2 Cell-side representation

The data processing follows Geneformer's rank-value encoding: each cell is depth-normalised, each gene is divided by its non-zero median across the large corpus (so housekeeping genes do not dominate), and genes are sorted by this relative expression. The [CLS] output, after a linear projector, is the cell embedding. Besides masked gene modeling, a SimCSE-style cell-cell contrastive loss uses two dropout passes of the same cell as positives, because input-level augmentations (shuffling, perturbing genes) would change the biological meaning. Momentum encoders enlarge the effective batch for both contrastive losses.

### 3.3 Cross-modal objectives and two-stage training

The text encoder has two modes as in BLIP: a unimodal BERT for contrastive alignment (C-T, symmetric InfoNCE between z_c and z_t), and a multimodal mode with cross-attention inserted after each self-attention layer that outputs a binary match probability (CTM, trained with hard negatives). Stage 1 trains the cell encoder with MGM and C-C only; stage 2 adds the PubMedBERT text encoder and all four losses. Each stage runs three epochs. At inference the cheap similarity score can be used to shortlist candidates before running the slower matching head. The cell encoder alone with a linear head (LangCell-CE) is used for fine-tuning tasks.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero/few-shot cell type annotation | PBMC10K; accuracy / macro F1 | LangCell 0-shot 86.5 / 89.6; best baseline at 9-shot (Geneformer) 88.0 / 78.6; LangCell 9-shot 96.8 / 95.2 |
| Zero/few-shot cell type annotation | PBMC3&68K | LangCell 0-shot 83.9 / 82.6; scGPT 9-shot 85.7 / 76.9 |
| Cell-text retrieval of unseen types | Tabula Sapiens, 161 types (66 absent from scLibrary); recall@k | Zero-shot LangCell beats BioTranslator trained on up to 30% (48) of the types |
| NSCLC subtype (LUAD vs LUSC) | 2,658 malignant cells; text built from disease descriptions | LangCell 0-shot 93.5 / 93.2 vs Geneformer 10-shot 73.1 / 73.1 |
| Batch integration without fine-tuning | PBMC10K, Perirhinal Cortex; scIB AvgBio / ASW_batch / S_final | PBMC10K S_final 87.6 vs 84.7 (Geneformer); Perirhinal Cortex 95.4 vs 88.7 (scGPT) |
| Pathway identification (41 hallmark pathways, multi-label) | Fine-tuned LangCell-CE | avg-AUROC 89.3 vs 82.8, avg-AUPRC 31.4 vs 23.9 (Geneformer) |
| Fine-tuned cell type annotation | PBMC10K, LiverCross, Zheng68K | LangCell-CE reported best on all three |

The headline is that zero-shot LangCell matches or beats few-shot fine-tuned single-cell models on PBMC annotation, and that text alignment also improves the cell encoder for tasks that were not in the text (pathways). Ablations show each added loss (C-C, C-T, CTM) helps and that combining similarity and matching scores beats either alone. Caveats: zero-shot gains are shown on PBMC-type datasets with few, well-described classes; baselines in the few-shot table were given only a linear head; the NSCLC task is binary; and α=0.2 was chosen from a sweep reported on the same PBMC benchmarks.

## 5. Related work

- **[Geneformer](geneformer.md)**: provides the cell encoder initialisation and the rank-value encoding; LangCell adds contrastive and text-based objectives on top.
- **[BioTranslator](https://doi.org/10.1038/s41467-023-36476-2)**: the earlier text-to-single-cell model and the main baseline for cross-type retrieval; it lacks a pretrained cell encoder.
- **[CellWhisperer](cellwhisperer.md)**: the same CLIP-style idea (align a transcriptome encoder with a text encoder for zero-shot labelling and retrieval), but with Geneformer and BioBERT, LLM-curated descriptions of GEO samples and CELLxGENE clusters, and an added chat LLM.
- **[scMMGPT](scmmgpt.md)** and **[InstructCell](instructcell.md)**: go beyond alignment to generation; LangCell itself notes it has no cell or text generation.

## 6. Limitations and open questions

- All pretraining text comes from OBO Foundry ontology definitions keyed by metadata, so descriptions for cells of the same type are nearly identical; the model learns label semantics rather than cell-specific biology. The authors acknowledge the limited text diversity.
- Model size and compute are not reported in the main text.
- The zero-shot scheme needs a good description per candidate class; how sensitive results are to the wording of these descriptions is not studied.
- Only scRNA-seq is handled, and there is no generation capability (authors' own limitations).
- Some fine-tuned annotation numbers (Table 4) are hard to attribute from the extracted text; the paper reports LangCell-CE as best on all three datasets.
