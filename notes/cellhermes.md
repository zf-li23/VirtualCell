---
node: CellHermes
status: done
filled: 2026-12-14
---

# CellHermes

> Turn both transcriptomes (ranked gene-name sentences) and a protein-protein interaction graph (relation statements) into question-answer pairs that emulate BERT, GPT and GNN self-supervised objectives, LoRA-tune LLaMA-3.1-8B-Instruct on a few hundred thousand of them, and use the result as a gene/cell encoder, a multi-task predictor and an explainer.

| At a glance | |
|---|---|
| Architecture | LLaMA-3.1-8B-Instruct with LoRA; no new tokens or modules; embeddings taken from the last token of the last layer (4,096-d) |
| Input | Cell sentences of the top 100 expressed protein-coding genes (optionally with cell metadata); PPI neighbourhoods up to 3 hops written as text; natural-language task instructions |
| Objective | Next-token loss on instruction-answer pairs that emulate masked gene modeling, autoregressive gene prediction, masked node prediction and masked link prediction |
| Parameters | 8B (LLaMA-3.1-8B-Instruct, LoRA-tuned) |
| Training data | Pretraining uses 0.1M transcriptome instructions (from about 1M CELLxGENE cells) + about 0.2M PPI instructions (BioGRID, about 20,000 genes), sampled from about 6M generated pairs |

## 1. Problem and motivation

Most omics foundation models are trained from scratch on one modality with a modality-specific architecture (transformers on expression, GNNs on interaction graphs). Their representations are hard to combine across omics layers or with text, and they cannot explain their outputs. The authors ask whether structured omics data can be "translated" into natural language so that an existing pretrained LLM, with its world knowledge and reasoning, can learn from several data forms at once and serve many tasks through one interface.

## 2. Core idea

Language as the universal adapter. Tabular data become gene sentences, graphs become relation statements, and every self-supervised objective becomes a question with an answer: "which genes are masked in this cell sentence", "what comes next", "which gene is the masked node given these neighbours", "is there an edge between these two genes". Because the question format is shared, one LLM can be trained on all of them with the same loss, and template variants that include different hop depths mimic different GNN designs. The paper's surprising empirical claim is that very little data suffices: adding transcriptome instructions beyond about 0.1M did not help gene embeddings and may cause catastrophic forgetting of language ability.

Once trained, the same model is used three ways: as an encoder (hidden states as gene or cell embeddings, optionally conditioned on a cell to obtain cell-specific gene embeddings), as a predictor (downstream tasks posed as questions, single-task or multi-task instruction tuning), and as an explainer (attention over gene tokens plus asking the model to justify its prediction).

## 3. Method

### 3.1 Overview

```text
CELLxGENE cells ─ normalise, protein-coding genes, rank ─ top 100 genes ─► cell sentence
BioGRID physical PPI ─ k-hop neighbourhoods (k ≤ 3) ─► relation statements
templates (GPT-4o paraphrases, 20 per task):
   MLM (mask genes, with / without metadata) | AR (predict next genes) | masked node | masked link
   └─ 0.1M sequence + 0.2M graph QA pairs ─► LoRA on LLaMA-3.1-8B-Instruct ─► CellHermes
uses: encoder (last-token hidden state) | predictor (instruction tuning on BioUniBench) | explainer (attention + text reasoning)
```

### 3.2 Self-supervised emulation corpus

Gene sentences follow Geneformer-style ranking after total-count normalisation and log transform, keeping the top 100 protein-coding genes (mitochondrial and ribosomal genes removed). MLM has two template types depending on whether cell metadata is included; AR gives a prefix and asks for the following genes. Graph tasks use five masked-node and ten masked-link template types differing in neighbourhood depth. In total about 2.27M MLM, 2.27M AR, 0.1M masked-node and 1.46M masked-link pairs were generated; the final model uses a random 0.1M sequence and 0.2M graph subset.

### 3.3 Encoder, predictor and explainer

Gene embeddings: the final sub-token hidden state when the gene symbol is given (BPE splits symbols into several tokens). Cell embeddings follow GenePT's two schemes: CellHermes-s embeds the cell sentence; CellHermes-w averages gene embeddings weighted by expression. Putting a cell's transcriptome in the prompt yields cell-specific gene embeddings, from which kNN gene networks (k = 15) and Louvain modules are built per cell type. The predictor is evaluated on BioUniBench, a new benchmark built from Perturbase, DepMap, BioGRID, CellMarker, CTD, Orphanet and DisGeNET (10 training and 13 test sets), with perturbation framed as STAMP-style DEG and direction prediction. The explainer selects the lowest-entropy attention head in the last layer and sums sub-token attention into gene scores.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Gene property prediction | TF range, dosage sensitivity, bivalent vs non-methylated, bivalent vs Lys4-methylated, GGI; 5-fold CV with RF / XGBoost | Reported best against 9 single-cell foundation models (including scGPT and C2S-Scale 27B), PCA and random embeddings |
| Data scaling | Base LLaMA, graph-only, transcriptome-only, and combined with 0.05M to full transcriptome data | Combined training best; little transcriptome data already sufficient, larger amounts can degrade (attributed to catastrophic forgetting) |
| Gene function structure | Correlation with GO / KEGG semantic similarity; enriched cluster fraction for k = 20 to 80 | Higher than competing models; cell-type-specific gene embeddings in an immune dataset also give higher enrichment |
| Cell-specific networks | HSPC vs CD8+ T cell networks | Identifies JAM3 degree change and CD8-specific modules enriched for T cell activation and cytotoxicity; co-expression networks give no meaningful modules |
| Cell embedding | Immune, Aorta, Lung, Pancreas, PBMC; scIB metrics | SCimilarity (23.4M cells) best overall; CellHermes-s top four on all datasets despite training on 0.1M cells |
| Multi-task prediction | BioUniBench: perturbation (unseen genes, combinations, cell lines), DepMap fitness, GI types, gene-set classification | Zero-shot beats baselines on perturbation DEG prediction; instruction tuning helps within cell line but hurts across cell lines; multi-task tuning keeps performance and helps related gene-set tasks |
| Explainer | >1,000 melanoma T cells with tumour-reactivity labels; cell-level and TCR-level splits | Beats a linear model in both splits (lower under TCR split); attention-ranked genes enriched for T cell activation |

The idea worth keeping is that self-supervised objectives across data forms can all be phrased as instructions, so a stock LLM can absorb a transcriptome and a PPI graph with a tiny corpus and still produce competitive gene embeddings. Caveats: the main text reports results only as figure-level comparisons, with no numbers; gene-level tasks may partly reflect the LLM's pre-existing literature knowledge of gene symbols (the authors argue against leakage using zero-shot tests in the supplement); BioUniBench is introduced by the same paper; and cell embeddings, the most common use of single-cell foundation models, are good but not the best.

## 5. Related work

- **[GenePT](genept.md)**: CellHermes reuses GenePT's two cell embedding schemes (sentence embedding and expression-weighted gene average) but obtains embeddings from a fine-tuned open LLM's hidden states instead of a closed embedding API, and encodes gene symbols rather than NCBI summaries.
- **[C2S-Scale](c2s-scale.md)**: the large-scale cell-sentence LLM used as a baseline; CellHermes uses the same ranked-gene text but about 0.1M cells and LoRA. (The paper describes C2S-Scale as trained from scratch, although C2S-Scale itself states it is initialised from Gemma-2 / Pythia.)
- **[CellTok](celltok.md)**: the opposite design choice for feeding cells to an LLM, learned discrete cell tokens rather than gene-name text.
- **[InstructGLM ("Language is All a Graph Needs")](https://arxiv.org/abs/2308.07134)** (GNN-as-language work, e.g. "natural language can emulate GNNs"): inspires encoding graph neighbourhoods of different hop depths as text templates.

## 6. Limitations and open questions

- Gene sentences keep only the top 100 genes and discard numeric values (authors note this and suggest bridging with domain models).
- The training corpus is small and only covers transcriptomes and one PPI network; other omics are future work.
- With no numbers in the main text, the size of the improvements over baselines cannot be judged without the supplementary figures.
- The finding that more transcriptome data hurts raises the question of whether the embeddings mostly come from the LLM's prior knowledge of gene names, lightly reshaped, rather than from the omics data.
- Text-based explanations are case studies; their faithfulness to the actual decision process is not evaluated.
