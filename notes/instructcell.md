---
node: InstructCell
status: done
filled: 2026-12-14
---

# InstructCell

> A multimodal instruction-tuned model that reads single-cell expression vectors through a Q-Former, writes text with a T5 backbone and writes count profiles through a scVI-like conditional VAE, so cell type annotation, drug sensitivity prediction and conditional cell generation can all be requested in free-form natural language.

| At a glance | |
|---|---|
| Architecture | T5-base encoder-decoder backbone + Q-Former cell encoder (MLP-produced keys/values, 8 learnable queries) + CVAE cell decoder with a ZINB likelihood, triggered by a special `<SIGNAL>` token |
| Input | Interleaved text instructions and raw expression vectors (unified vocabulary of 18,961 genes, built from the union of per-dataset top 3,600 HVGs), wrapped in `<CELL>` ... `</CELL>` |
| Objective | Seq2seq text loss for understanding tasks; text loss + CVAE ELBO (ZINB reconstruction + KL) conditioned on the `<SIGNAL>` hidden state for generation; trained end-to-end, multi-task |
| Parameters | not reported (T5-base backbone) |
| Training data | 299,155 human and mouse cells across many tissues; about 7,300 GPT-4o-generated instruction-response templates; no large-scale unlabeled pretraining of the cell side |

## 1. Problem and motivation

Single-cell foundation models need large-scale pretraining plus task-specific fine-tuning and code, which makes them hard to use for non-experts. The text-only alternative (Cell2Sentence-style gene-name sentences) lets an LLM follow instructions, but keeping only top-expressed genes loses information in lowly expressed genes, keeping all genes blows up context length, and turning counts into text loses numeric precision; generated cells also come back as normalised, non-integer values. The authors want a model that treats expression as its own modality, follows varied natural-language instructions, and can output either text or a cell.

## 2. Core idea

Borrow the BLIP-2 / multimodal-LLM recipe and add a generation head for cells. A Q-Former compresses a full expression vector into a few query tokens that sit in the language model's input sequence next to text tokens, so the backbone sees exact numeric information about all genes without long sequences. For generation, the model emits a `<SIGNAL>` token; its last-layer hidden state becomes the condition of a CVAE decoder that samples a count profile under a ZINB distribution, as in scVI. Because text output and cell output share one backbone, understanding and generation tasks are trained together and reinforce each other.

The second ingredient is the instruction data. GPT-4o writes thousands of instruction and response templates while role-playing users with different personalities, motivations and expertise levels, so the model is robust to how a question is phrased.

## 3. Method

### 3.1 Overview

```text
"Which cell type is this mouse pancreas cell? <CELL> x </CELL>"
   text tokens ─► T5 embeddings ┐
   x (18,961-d counts) ─► MLP ─► t key/value vectors ─► Q-Former (8 queries) ─► 8 cell embeddings ┘
                                                     ─► T5-base encoder-decoder
     ├─ understanding (CTA, DSP): decode answer text
     └─ generation (CPCG): decode text ... <SIGNAL> ─► h<SIGNAL> ─► CVAE decoder (z ~ N(0, I)) ─► ZINB ─► count profile
```

### 3.2 Instruction data

Three tasks: conditional pseudo-cell generation (CPCG, conditions such as cell type, tissue, species), cell type annotation (CTA) and drug sensitivity prediction (DSP; sensitive / resistant, plus "holiday" in one dataset). Required attributes are placeholders in templates; optional attributes add context. One GPT-4o call writes instruction templates (from a sampled personality, motivation and proficiency level), a second writes matching response templates, filtered by length and placeholder presence, and deduplicated with ROUGE-L (rewrite or drop above 0.75). Final counts are 2,787 (CTA), 2,395 (DSP) and 2,080 (CPCG). Two variants are trained: "chat" with conversational responses and "instruct" with bare answers. Answers from the chat version are extracted with xFinder (over 99.97% extraction accuracy on a constructed test set).

### 3.3 Architecture and training

Mouse genes are mapped to human orthologs; each dataset is split 8:1:1. The Q-Former MLP output is split into t vectors used as keys and values for cross-attention by the learnable queries. The CVAE splits its latent into a 256-d expression latent with a standard Gaussian prior and a library-size latent with a log-normal prior, with a weight α on the KL terms. The training objective switches per sample between pure text loss and text loss plus reconstruction. All datasets and tasks are mixed with randomly sampled templates, and training runs 160 epochs.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Conditional cell generation | Tabula Sapiens, Mouse Atlas, PBMC68K (and a fourth dataset); ΔsKNN, pKNN, MMD in a UMAP space | Both versions closer to real cells than scGAN, scDiffusion and Cell2Sentence, with clearly lower MMD; marker gene dot plots of generated cells match real cells; generated clusters slightly tighter than real ones |
| Cell type annotation | Xin-2016, Segerstolpe-2016, He-2020-Liver, Ma-2020, Bastidas-Ponce-2019 (human and mouse; over 94,000 cells, 40+ types); accuracy and F1 | On par with or above fine-tuned scBERT, scGPT and Geneformer on nearly all datasets; per-class accuracy above 0.9 for most types |
| Drug sensitivity | GSE117872, GSE110894, GSE149383 | Best on all metrics for the first two; comparable to foundation models on GSE149383; per-class accuracy above 0.95 |
| Robustness | Seen vs unseen templates; with or without multiple-choice options | Generation metrics unchanged on unseen templates; options barely affect accuracy; instruct slightly more robust than chat |
| Response quality | 500 sampled templates, Claude 3.5 Sonnet as judge | 97% of responses rated at or above the ground-truth response quality |
| Ablations | Q-Former vs MLP; number of queries; multi-task vs single-task; pretrained vs random T5; template ratio | Q-Former better than MLP; 8 queries best; multi-task better on all tasks; pretrained weights matter for classification but not for generation; more templates give more stable outputs |

The memorable finding is that a modest backbone (T5-base) with a Q-Former input and a scVI-style output head can match fine-tuned single-cell foundation models on annotation and drug response without any large-scale cell pretraining, while also generating count-valued cells from text. Caveats: almost all quantitative results are shown only in figures (radar and bar charts), so exact margins are hard to read from the text; evaluation is within-dataset (8:1:1 splits of the same datasets used for training), so this tests in-distribution performance; generation metrics are computed in a 2D UMAP space; and response quality is judged by another LLM, not by experts.

## 5. Related work

- **[Cell2Sentence](cell2sentence.md)**: the main text-only baseline; InstructCell argues gene-name sentences lose lowly expressed genes and numeric precision, and replaces them with a dedicated cell encoder and decoder.
- **[CellWhisperer](cellwhisperer.md)**: also inserts cell embeddings into a language model as soft tokens, but uses a frozen pretrained transcriptome encoder and only reads cells; InstructCell trains its encoder from scratch and can also generate cells.
- **[scMMGPT](scmmgpt.md)**: a later model that similarly couples a cell model and a text model in both directions (cell-to-text and text-to-cell), but builds on pretrained single-cell and language models.
- **[BLIP-2 (Q-Former)](https://arxiv.org/abs/2301.12597) / [scVI (ZINB VAE)](https://doi.org/10.1038/s41592-018-0229-2)**: the two components reused for cell input and output.

## 6. Limitations and open questions

- Only three tasks and a limited set of datasets; each test set comes from the same datasets as training, so zero-shot generalisation to new datasets or unseen cell types is not tested.
- The cell encoder is trained from scratch on about 300,000 cells, so it does not benefit from atlas-scale pretraining; whether a pretrained encoder would help is not explored.
- The fixed 18,961-gene vocabulary built from training HVGs limits applicability to datasets with other gene panels.
- Exact numbers for baselines and InstructCell are only in figures; the text reports relative statements.
- Multi-round dialogue, perturbation response and free-form cell description are left for future work (authors' own list).
