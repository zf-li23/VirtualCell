---
node: Cell2Sentence
status: done
filled: 2026-12-14
---

# Cell2Sentence

> Turn each cell into a "cell sentence" of gene names sorted by expression, so that an off-the-shelf causal language model can be fine-tuned on single-cell data with plain text tooling, and generate, classify and describe cells in the same vocabulary as natural language.

| At a glance | |
|---|---|
| Architecture | Off-the-shelf decoder-only LLMs (GPT-2 small/medium/large, Pythia-160m), fully fine-tuned |
| Input | Cell sentence: gene symbols ranked by decreasing expression (top 100 genes for GPT-2; full sentence up to 9,200 tokens for Pythia-160m), wrapped in natural-language prompt templates |
| Objective | Standard causal language modeling loss on prompt + cell sentence / label / abstract text |
| Parameters | fine-tuned GPT-2 small / medium / large and Pythia-160m |
| Training data | Fine-tuning on an immune tissue atlas (273,502 cells, 35 cell types) and 99 human CELLxGENE datasets (37M cells) plus a cytokine stimulation dataset |

## 1. Problem and motivation

Single-cell models up to this point (scVI, scGen, scGPT, Geneformer) are specialised architectures trained from scratch on expression matrices. They cannot use the knowledge and text abilities that pretrained LLMs already have, they need custom code, and they cannot speak natural language about a cell. The authors want the opposite: change the data, not the model, so that any LLM and the standard Hugging Face stack can be used directly, and so that cells and text (cell types, tissues, study abstracts) can live in one token stream.

## 2. Core idea

Rank-ordering is almost lossless. Within a cell, gene expression follows an inverse-rank (Zipf-like) relationship, so a gene's log expression is close to a linear function of its log rank. Writing a cell as its gene names in descending order therefore keeps most of the information, and the original expression can be recovered with a per-dataset linear fit (R² of 0.815 on the immune dataset). Once a cell is a sentence of gene symbols, "generate a cell of type X", "what type is this cell" and "summarise the study this cell came from" are all ordinary next-token prediction, and the LLM's pretraining on text can help with the label side of the problem.

Multimodality is handled by converting the cell into text before embedding, rather than with a separate cell encoder and an alignment module.

## 3. Method

### 3.1 Overview

```text
counts matrix ─ QC + normalise (sum 1e4, log10) ─ rank genes per cell ─► cell sentence "MALAT1 VIM RPL10A ..."
                                       │ fit e = a_d · log(rank) + b_d per dataset (kept for decoding)
prompt template + cell sentence (+ label / abstract) ─► GPT-2 / Pythia (causal LM fine-tuning)
generation: prompt "Generate ... for a CD4 T cell" ─► gene names ─► drop invalid, average duplicate ranks ─► linear model ─► expression vector
classification / text: prompt + cell sentence ─► cell type / combinatorial label / abstract summary as text
```

### 3.2 Cell sentence transformation and inverse mapping

Preprocessing is standard Scanpy QC (genes in at least 200 cells, cells with at least 200 genes, cells with more than 2,500 counts or more than 20% mitochondrial reads removed), then total-count normalisation to 10,000 and log10(1+x). Each cell becomes its expressed genes in descending order. For decoding, a linear regression from log rank to expression is fitted per dataset and stored. Generated sentences are cleaned by ignoring invalid gene names and averaging the ranks of repeated genes; genes not mentioned get zero expression. A global gene dictionary fixes the length of the decoded vector.

### 3.3 Tasks and training

About 20 prompt templates wrap cell sentences and labels in natural language. Tasks: unconditional generation, cell-type-conditioned generation, cell type and tissue prediction, perturbed cell generation from a (cell type, cytokine, exposure) label triple, combinatorial label classification, and two text tasks on the multi-tissue data: generating an abstract summary from a cell sentence and generating a cell from an abstract. Synthetic abstract summaries are used to augment the original abstracts. Models are first fine-tuned on large single-cell corpora and optionally fine-tuned again for a downstream task. GPT-2 sees only the top 100 genes because of compute; Pythia-160m with rotary embeddings is given a 9,200-token context so it can read and write full cell sentences.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Rank-to-expression reconstruction | Immune tissue (PBMC) data, linear model on log rank | R² 0.815; UMAP of reconstructed cells keeps the geometry of the original data |
| Cell-type-conditioned generation | Immune tissue, 35 types, 500 held-out cells per type; k-NN accuracy and Gromov-Wasserstein distance | C2S (Pythia-160m) k-NN accuracy 0.259 / 0.275 at k=3 / 10 vs about 0.23 to 0.24 for scGen, scVI and scDiffusion and about 0.18 for scGPT; GW distance 54.3 vs 72.0 (scDiffusion), about 300 (scVI, scGen), 2,990 (scGPT) |
| Unseen perturbation generation | Cytokine stimulation, 140 combinatorial labels, 10 held out; correlation of mean expression | Pearson R 0.924 vs 0.681 (scGen) and 0.004 (scGPT); top-20 DE Pearson 0.973 vs 0.719 (scGen) |
| Combinatorial label classification | Cytokine stimulation, L1000, GTEx; few samples per class; exact (full) label accuracy | C2S (GPT-2 large) 0.149 / 0.202 / 0.152 vs best baseline 0.134 (Geneformer) / 0.168 (k-NN) / 0.123 (Geneformer); also best on partial-label accuracy and AUROC |
| Abstract generation from one cell | 19 held-out CELLxGENE studies, 30 cells each; embedding similarity to the true abstract | Only C2S (GPT-2 small/large) gives significant T and KS tests (p = 0.003 / 0.004); MMD 0.198 vs 0.298 for 10-shot GPT-3.5-Turbo and 0.64 to 0.75 for Mixtral / Mistral |

The lasting finding is that rank order alone carries enough information for an unmodified small LLM to generate realistic cells and to beat dedicated single-cell models on these benchmarks, and that the same model can map a single cell to study-level text that larger general LLMs cannot produce from the gene list. Caveats: absolute numbers are low (full-label accuracy around 0.15 to 0.2), scGPT was reimplemented for conditional generation because no code was released and its AUROC of 0.500 in classification suggests a degenerate baseline, the classification comparison uses a different C2S model (GPT-2 large) from the generation comparison (Pythia-160m), and all models are small (at most GPT-2 large).

## 5. Related work

- **[C2S-Scale](c2s-scale.md)**: the direct successor from the same group; keeps cell sentences but scales to Gemma-2 / Pythia models up to 27B parameters, a much larger multi-task corpus and reinforcement learning.
- **[CELLama](cellama.md)**: also writes cells as sorted gene lists, but feeds them to a sentence-embedding model to get cell embeddings rather than training a generative LLM.
- **[InstructCell](instructcell.md)**: shares the goal of talking to cells in natural language, but encodes expression with a dedicated cell encoder/decoder attached to a T5 backbone instead of serialising genes as words.
- **[Geneformer](geneformer.md)**: the rank-value encoding of genes is the same intuition (order genes by expression), but Geneformer uses a gene-ID vocabulary and a BERT-style model trained from scratch, without any natural language.

## 6. Limitations and open questions

- Only the top 100 genes are seen by the GPT-2 models; low-expressed but informative genes are dropped, and decoding gives zero to every unmentioned gene.
- The inverse mapping is a single linear fit per dataset, so generated expression has no cell-specific scale and discards technical variation such as library size.
- Gene symbols are split by a generic BPE tokenizer into several sub-word tokens, which makes sequences long; the paper does not analyse how this affects learning.
- The paper does not report a variance-explained number for datasets other than the immune one in the main text (other tissues are in an appendix figure).
- The abstract-generation evaluation measures embedding similarity to the source study's abstract, which tests tissue and context recognition more than new biological insight.
- No code link is given in the paper ("we plan to open-source our software").
