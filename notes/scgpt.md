---
node: scGPT
status: done
filled: 2026-12-14
---

# scGPT

> A generative pretrained transformer over 33 million human cells that treats genes as tokens with binned expression values, and adapts GPT-style generation to unordered genes through a special attention mask, then fine-tunes for annotation, integration, perturbation and gene-network tasks.

| At a glance | |
|---|---|
| Architecture | Transformer (12 blocks, 8 heads, embedding size 512) with a custom generative attention mask; FlashAttention |
| Input | Gene tokens + per-cell binned expression values + optional condition tokens (perturbation, etc.); a `<cls>` token for the cell embedding |
| Objective | Iterative generation of masked ("unknown") gene expression from known genes (gene prompt) and from the cell embedding (cell prompt), MSE loss |
| Parameters | not reported |
| Training data | 33M non-disease human cells from CELLxGENE (51 organs/tissues, 441 studies); plus seven organ-specific models (e.g. blood, 10.3M cells) and a pan-cancer model |

## 1. Problem and motivation

Machine learning in single-cell biology was fragmented into task-specific models, each trained on small datasets. The authors wanted one foundation model, pretrained on atlas-scale data, that learns both gene and cell representations and can be fine-tuned for many tasks ("pretrain universally, fine-tune on demand"). Geneformer had already trained a transformer on rank-ordered genes; scGPT aimed to model expression values directly and to borrow the generative pretraining paradigm of GPT. The difficulty is that genes in a cell have no natural order, so there is no "next gene" for causal language modelling.

## 2. Core idea

1. **Expression as relative bins.** Raw counts mean different things across sequencing depth and protocols. scGPT bins the non-zero expression of each cell into B intervals that each hold an equal share of the cell's expressed genes, with bin edges computed per cell. A value in the highest bin always means "among the highest-expressed genes in this cell", which makes values comparable across batches.
2. **Generation without order.** Instead of a causal mask, a specialised attention mask lets each "unknown" gene attend only to the `<cls>` token, the known genes and itself, not to other unknown genes. At inference, generation proceeds over K rounds: in each round the most confident 1/K of the remaining unknown genes are committed and become known for the next round. This is autoregressive in confidence order rather than position order, and the same mechanism supports prompting from a set of genes or from a cell embedding.

## 3. Method

### 3.1 Overview

```text
cell (raw counts)
   │  keep non-zero genes (pretraining; ≤1,200 sampled), per-cell value binning
   ▼
token_i = emb_gene(g_i) + emb_value(bin_i) [FC layer] + emb_condition(c_i)
   │   prepend <cls>
   ▼
12 × transformer block with generative attention mask
   │   (unknown gene → <cls> + known genes + itself)
   ├── <cls> output ──► cell embedding h_c
   └── gene outputs ──► MLP ──► predicted expression for unknown genes
```

### 3.2 Tokenisation and embeddings

- Gene names form the vocabulary (union over studies, covering the human genome), plus `<cls>` and `<pad>`.
- Binned values pass through a fully connected layer rather than a lookup table, to preserve their ordinal relation.
- Condition tokens are position-wise (for example a binary flag marking perturbed genes).
- Batch and modality tokens are treated differently: they are not fed into the transformer but concatenated to its output before the fine-tuning heads. The rationale is to avoid the transformer attending mostly within one modality, and to let the expression decoder absorb batch/modality effects so the cell and gene representations are freed from them.

### 3.3 Generative pretraining

Each training step runs two passes on the same cell. In the gene-prompt pass, a fraction of genes (sampled from 0.25, 0.50, 0.75) are marked unknown and predicted from the known genes. In the cell-prompt pass, the cell embedding produced by the first pass replaces the `<cls>` input and the unknown genes are predicted again. The two MSE losses are summed. Only non-zero genes are input during pretraining; cells with more than 1,200 expressed genes are subsampled each iteration. Training ran for six epochs with Adam, batch size 32.

### 3.4 Fine-tuning objectives

The paper provides a menu of objectives combined per task:

- **GEP**: masked expression prediction (BERT-like) on the fine-tuning data; **perturb-GEP** predicts post-perturbation expression instead.
- **GEPC**: predicts each gene's expression from the cell embedding through an inner product with a gene query vector, to push information into the cell embedding.
- **ECS** (elastic cell similarity): pushes similar cell pairs (cosine above a threshold β) closer and dissimilar ones apart.
- **DAR**: a batch classifier with gradient reversal, for batch correction; DSBN (domain-specific batch norm) is also used in integration.
- **Cell type classification**: an MLP on the cell embedding with cross-entropy.

Task recipes: annotation uses classification with all genes (zero and non-zero); integration uses GEP + GEPC + ECS + DAR + DSBN on HVGs; perturbation prediction pairs a random control cell (input, log1p values, with a perturbation flag token) with a perturbed cell (target); multi-omic integration reuses only the pretrained gene embeddings and trains a new 4-layer model with modality tokens for peaks and proteins.

### 3.5 Gene-network inference

Two routes: (1) a k-NN similarity graph over gene embeddings, clustered with Leiden into gene programs; (2) attention maps from the last layer, rank-normalised by row then column and averaged over heads, compared between control and perturbed cells to find the genes most influenced by a perturbed gene.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Cell type annotation | hPancreas, multiple sclerosis (healthy → MS), tumour-infiltrating myeloid (6 cancer types → 3 unseen) | Outperformed TOSICA and scBERT on accuracy, precision, recall and macro F1 on all three; about 0.85 accuracy on MS |
| Perturbation prediction | Adamson, Replogle, Norman Perturb-seq; unseen genes | Highest Pearson-delta on all three vs GEARS and linear baseline; 5–20% higher on post-perturbation changes |
| Reverse perturbation | Norman subset of 20 genes (210 combinations), trained on 39 | Relevant perturbation in top-1 for 91.4% of 7 test cases; correct combination within top-8 for 65.7% |
| Batch integration | PBMC 10k, COVID-19 (18 batches), perirhinal cortex | AvgBIO 0.821 on PBMC 10k vs Harmony 0.784, scVI 0.753, Seurat 0.724; competitive on the others |
| Multi-omic integration | 10x Multiome PBMC (RNA+ATAC); BMMC (RNA+protein, 90k cells, 48 types); ASAP PBMC (mosaic) | AvgBIO 0.758 vs scGLUE 0.747 and Seurat v4 0.722 on Multiome; 0.697 vs 0.600 on BMMC; better batch mixing than scMoMaT on ASAP |
| GRN / gene programs | Immune human dataset; Adamson CRISPRi | More Reactome pathways enriched than a co-expression network at all resolutions; top 20 DDIT3-influenced genes all ChIP-Atlas targets, 19/20 for BHLHE40 |

Two analyses are the most transferable: (1) fine-tuned performance improved as pretraining data grew from 30,000 to 33 million cells with fixed model size, and (2) pretraining context matters: on COVID-19 integration, a brain model (13M cells) trailed the blood model of similar size by 8%, while whole-human, blood and lung models did best.

Points to read with caution: most headline wins come after task-specific fine-tuning, and the authors acknowledge that pretraining does not remove batch effects, so zero-shot embeddings may suffer under strong technical variation. Annotation baselines are limited to two transformer methods, and the reverse-perturbation result rests on seven test cases.

## 5. Related work

- **[Geneformer](geneformer.md)**: the direct predecessor in spirit; it uses rank-ordered gene tokens and a BERT-style encoder. scGPT keeps expression magnitude through value binning and replaces masked prediction with mask-based generation.
- **[scBERT](scbert.md)**: an earlier transformer with binned expression, used here as an annotation baseline.
- **[CellPLM](cellplm.md)**: argues that scGPT-style models treat cells as independent "sentences" and instead models cell–cell relations and spatial context.
- **[scGPT-spatial](scgpt-spatial.md)**: the same group's continual pretraining of scGPT on spatial transcriptomics.

## 6. Limitations and open questions

- Zero-shot cell embeddings are not batch-corrected by pretraining; batch correction comes from fine-tuning objectives (DAR, DSBN, batch tokens in the decoder).
- The "generative" claim mostly concerns the pretraining objective; the paper does not evaluate the quality of whole-transcriptome generation from cell prompts as a standalone task.
- Multi-omic integration discards most of the pretrained model (only gene embeddings are reused), so it is unclear how much of that result comes from pretraining.
- The scaling evidence varies data size at a fixed parameter count; model-size scaling is not studied in the main text.
- Evaluation lacks definitive biological ground truth for several tasks (GRN, integration), which the authors themselves flag. Later independent benchmarks of zero-shot performance are not covered by this paper.
