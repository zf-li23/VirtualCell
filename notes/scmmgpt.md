---
node: scMMGPT
status: done
filled: 2026-12-14
---

# scMMGPT

> Joins a pretrained single-cell model (scGPT) and a pretrained text LLM (LLaMA-2 7B) with two projectors, one per direction, and pretrains them on 27 million CELLxGENE cells paired with text descriptions: first a discriminative cell-text alignment stage, then a generative stage for cell-to-text and text-to-cell translation. The aim is better cell representations for annotation and clustering, not a chat interface.

| At a glance | |
|---|---|
| Architecture | scGPT cell encoder + LLaMA-2 7B decoder; cell-to-text projector = Q-Former with 32 queries initialised from BiomedBERT; text-to-cell projector = cross-attention layers whose output soft-prompts scGPT |
| Input | Normalised expression of the top 2,048 expressed genes per cell (gene identities plus values, not a ranked list); text descriptions built from CELLxGENE metadata plus OBO Foundry and Wikipedia definitions |
| Objective | Stage 1: cell-text InfoNCE + cell-text matching cross-entropy, plus a cell-cell contrastive loss on augmented views; Stage 2: autoregressive cell-to-text loss + MSE text-to-cell expression loss |
| Parameters | LLaMA-2 7B (LoRA) + scGPT encoder + two projectors; total not reported |
| Training data | 27M human cells (filtered from 60M) with paired text; Stage 1 for 5 epochs, Stage 2 for 1 epoch |

## 1. Problem and motivation

Single-cell foundation models such as scGPT and Geneformer learn only from expression and miss the knowledge in text: what a cell type does, which tissue and species it comes from. Earlier cell-text models fixed this in ways the authors see as lossy. Some use a general text LLM or a randomly initialised cell encoder and so lose the prior learned from large scRNA-seq corpora. Others turn cells into "cell sentences" of the top 30 to 100 genes, or drop expression values and low-abundance genes; a preliminary experiment shows cell sentences cost annotation accuracy. Most also optimise only text generation for chat use, while the tasks that matter most day to day (annotation, clustering) need a well-aligned, discriminative embedding.

## 2. Core idea

Keep the strong unimodal models and connect them carefully. Expression stays numeric through scGPT, which models gene identities together with their values. Text goes through LLaMA-2. Two separate projectors give each direction its own path: a Q-Former maps cells into the LLM's token space, and cross-attention maps LLM output back into scGPT as a soft prompt. Training is split into a discriminative stage, which builds a shared space and a "pick the right description" ability usable directly for annotation, and a generative stage that trains translation in both directions so text knowledge flows back into the cell encoder. Contrastive learning on augmented cells, designed to imitate dropout and technical noise, makes the cell embedding robust before and during alignment.

## 3. Method

### 3.1 Data

Around 60M human cells were downloaded from CELLxGENE and filtered and deduplicated to 27M cells across many tissues. Each cell keeps its top 2,048 expressed genes, with row-wise normalisation. Each cell's text merges its CELLxGENE metadata (cell type, tissue, disease, donor sex) with free-text definitions of the cell type and disease from OBO Foundry ontologies and Wikipedia, for example "This cell is a classical monocyte, sourced from the lung of Homo sapiens ... Classical monocyte is a monocyte that responds rapidly to microbial stimuli ...".

### 3.2 Architecture

```text
expression x ─► scGPT ─► h_cell ─► Q-Former (32 queries, BiomedBERT init) ─► c ──► LLaMA-2 7B ─► description
                                    BERT inside Q-Former ◄─ text t   (Stage 1 alignment between c and t)
text t ─► LLaMA-2 ─► MLP ─► cross-attention projector ─► soft prompt ─► scGPT ─► pseudo-cell x'
```

### 3.3 Stage 1: discriminative alignment

scGPT encodes the cell and the Q-Former turns it into a cell feature; the BERT module inside the Q-Former encodes the description. The loss is InfoNCE over cell-text pairs plus a binary cell-text matching cross-entropy, in the style of BLIP-2. Only the cell encoder and the Q-Former are updated. In parallel, two augmented views of each cell (random masking of expressed genes, which mimics zero inflation, and multiplicative Gaussian jitter on non-zero values) are pulled together with a contrastive loss, with other cells in the batch as negatives.

### 3.4 Stage 2: generative translation

The cell-to-text projector is frozen. For cell to text, LLaMA-2 generates the description autoregressively, conditioned on the projected cell tokens. For text to cell, LLaMA-2 encodes the description, a small MLP and the cross-attention projector turn the result into a soft prompt, and scGPT's gene prediction head outputs a pseudo-cell expression vector trained with MSE against the true normalised expression. The text LLM (through LoRA), scGPT and the text-to-cell projector are updated on the sum of the two losses.

### 3.5 Downstream use

- **Annotation:** score a cell against the descriptions of all candidate cell types with a weighted sum of the contrastive and matching losses, and pick the lowest; zero-shot directly, or after fine-tuning with the Stage 1 loss.
- **Clustering and batch correction:** take embeddings from the scGPT encoder after both stages, zero-shot.
- **Description generation:** fine-tune the LLM with the cell-to-text loss while scGPT and the Q-Former stay frozen.
- **Perturbation prediction:** fine-tune following scGPT's setting.
- **Pseudo-cell generation:** text to cell (results only in the appendix).

## 4. Results

| Task (dataset) | Metric | scMMGPT | Best other reported |
|---|---|---|---|
| Clustering (PBMC-10K) | Avg-bio | 0.854 | 0.821 (scGPT) |
| Clustering (COVID-19) | Avg-bio | 0.545 | 0.504 (scGPT) |
| Description generation (immune tissue) | Cell type accuracy from text | 87.56% | 68.19% (LLaMA2-7B-Instruct), 59.24% (C2S Large) |
| Description generation (immune tissue) | BLEU-2 | 91.45% | 73.38% (C2S Large) |
| Perturbation (Adamson) | Pearson delta | 0.631 | 0.616 (scGPT), 0.531 (GEARS) |
| Out-of-distribution annotation (Tabula Sapiens, 161 types) | Acc@1 / Acc@5, zero-shot | 49.1% / 83.1% | — |

- **Annotation with fine-tuning** (Multiple Sclerosis, PBMC-3K, hPancreas, Myeloid) against scBERT, scGPT, Geneformer, LangCell and scELMo: the authors report the best accuracy on all four datasets and up to about 10% higher F1, with the largest relative gain (13.58%) on Multiple Sclerosis. The extracted table is scrambled, so per-dataset numbers are not copied here.
- **Clustering** also improves batch metrics: Avg-batch rises by at least 4% on both datasets.
- **Out-of-distribution annotation:** zero-shot scMMGPT beats some fine-tuned baselines (BioTranslator, LangCell), and reaches Acc@1 60.9% after fine-tuning on 30% of the cell types.
- **Ablations** (annotation): every part helps. Replacing pretrained scGPT with a random encoder, dropping InfoNCE or matching, dropping Stage 2 or either generative direction, using only metadata or only free text, and replacing the Q-Former with an MLP all lower accuracy and F1.

## 5. Related work

- [LangCell](langcell.md) also aligns cells with ontology text using contrastive plus matching losses and does zero-shot annotation by text similarity. scMMGPT adds a generative LLM and a text-to-cell direction, and compares with LangCell directly.
- [Cell2Sentence](cell2sentence.md) is the main approach it argues against: cell sentences of top genes lose expression values, while scMMGPT keeps scGPT's numeric input. It beats C2S models at description generation.
- [scGPT](scgpt.md) is the cell encoder inside scMMGPT; the paper shows that the text stages improve its embeddings for clustering and perturbation prediction.
- [CellWhisperer](cellwhisperer.md) and [InstructCell](instructcell.md) also link a cell encoder to a language model but aim at chat and instructions. scMMGPT puts representation quality first.

## 6. Limitations and open questions

- The fine-tuned annotation table could not be read reliably from the extracted text, so the gains on individual datasets are taken from the authors' summary.
- Annotation is a choice among the candidate descriptions given, so truly new types still need a text label to match; out-of-distribution accuracy without fine-tuning is under 50% Acc@1.
- Description generation is tested on one immune dataset, and the target descriptions are templated from metadata plus ontology definitions, so high BLEU partly means reproducing the template.
- The model covers only human scRNA-seq; other species and modalities such as scATAC-seq and CITE-seq are left for future work.
- Pretraining needs a 7B LLM in the loop, but clustering and batch correction use only the scGPT encoder at inference. The paper does not report the training cost, so it is unclear whether a cheaper text encoder would give similar gains for the embedding tasks.
