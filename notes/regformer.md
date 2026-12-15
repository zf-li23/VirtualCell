---
node: RegFormer
status: done
filled: 2026-12-14
---

# RegFormer

> A Mamba (state-space) foundation model for scRNA-seq that orders each cell's genes by a motif-derived gene regulatory network, from upstream regulators to downstream targets, so that a sequence model can learn along regulatory hierarchy instead of an arbitrary or expression-ranked order; linear-time scanning allows contexts of up to 10,000 genes.

| At a glance | |
|---|---|
| Architecture | Stack of Mamba blocks (MLP, convolution and selective state-space module), hidden size 256; about 50M parameters |
| Input | Genes topologically sorted by a directed acyclic GRN prior; each gene = token embedding (identity) + value embedding (log-normalised expression); context 1.2k or 10k genes |
| Objective | Weighted sum of masked value prediction (40% masked, MSE), GEPC-style expression reconstruction from the cell embedding, and next-gene-token prediction along the topological order ("regulatory role prediction", TOPO) |
| Parameters | about 50M |
| Training data | 25M human cells from 45 tissues, multiple technologies, developmental and disease contexts |

## 1. Problem and motivation

Transformer foundation models (scGPT, Geneformer, scFoundation, scBERT) borrow NLP machinery designed for ordered sequences, but genes in a cell have no order, and the models neither use prior knowledge about regulation nor scale well to long gene lists because attention is quadratic. The authors wanted to inject regulatory structure as an inductive bias and to process much longer gene sequences efficiently. Earlier Mamba models for RNA (DGRNA, Orthrus, SC-MAMBA2) either target sequences or splicing, or model gene–gene interactions without biological priors.

## 2. Core idea

1. **Give genes a biologically meaningful order.** A GRN is built by linking transcription factors to their top-20 target genes using CisTarget motif rankings, pruned (with Node2Vec guidance and iterative edge removal) into a directed acyclic graph that keeps over 92% of edges. Genes are then topologically sorted so that regulators always precede their targets. A sequence model reading in this order sees information flow along regulatory direction. Multiple valid topological orders exist, but all respect the same partial order.
2. **Use a state-space model rather than attention.** Mamba's linear-time recurrence handles 10,000-gene inputs and, being sequential, naturally exploits the imposed order. Next-token prediction over the sorted sequence (TOPO) explicitly teaches the model which genes come downstream of which.

## 3. Method

### 3.1 Overview

```text
GRN prior: CisTarget motif → TF → top-20 targets ──► prune to DAG ──► topological order
                                                                        │
cell (normalised, log1p) ──► select genes, sort by GRN depth ◄──────────┘
   ▼
token_i = emb_gene(g_i) + emb_value(x_i)
   ▼
Mamba blocks (conv + selective SSM + MLP)
   ├── masked positions ──► expression value (MVP, MSE)
   ├── cell embedding × gene query ──► expression (GEPC, MSE)
   └── next position ──► next gene token in the topological order (TOPO, cross-entropy)
```

### 3.2 GRN prior

The final network contains 13.4% TF nodes and 86.6% targets arranged across hierarchical depths, with degree and path-length distributions preserved after pruning. Cycles (feedback loops) are removed by construction; the authors argue that cyclic effects can still be captured implicitly through expression.

### 3.3 Downstream use

- Cell embeddings for clustering and integration, evaluated with the BioLLM framework.
- Cell type annotation with frozen or fine-tuned backbone.
- GRN reconstruction from cosine similarity of gene embeddings.
- Perturbation prediction by plugging RegFormer gene embeddings into GEARS.
- Drug response: RegFormer expression embeddings combined with a graph convolutional encoder of drug structure to predict IC50 (DeepCDR-like).

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Ablations | Trained on 1M blood cells, eight validation datasets | Replacing Mamba with a Transformer, random gene order, shuffled/removed GRN edges, value-only embeddings, binned (classification) values, or dropping any objective all lowered ASW; dropping TOPO hurt most; extending context from 1.2k to 10k genes improved clustering |
| Cell embeddings | Lung, bone marrow, dendritic cells, pancreas (BioLLM) vs scGPT, Geneformer, scFoundation, scBERT | Highest ASW; stable across numbers of HVGs where others decline |
| Cell type annotation | Six or seven datasets incl. Zheng68k, blood, liver, small intestine, kidney, MS | Higher macro-F1 and comparable accuracy vs all baselines; frozen backbone already beats other foundation models; fine-tuning beats training from scratch |
| GRN reconstruction | Human lung | Higher functional similarity and more GO enrichments than other foundation models and traditional methods; GATA3 regulon in T cells, SPI1 in myeloid cells |
| Perturbation | Adamson and Norman via GEARS | Competitive MSE and Pearson with scFoundation and scGPT embeddings |
| Drug response | Cancer cell lines, IC50; leave-drug-out | Highest PCC and SRCC vs DeepCDR, Geneformer, scGPT, scBERT, scFoundation; beats DeepCDR on nearly all unseen drugs |

The most interesting result is the ablation showing that the GRN-guided order and the TOPO objective both matter, with random order or shuffled edges degrading cell embeddings. This supports the idea that a sequence model benefits from a biologically meaningful order, not just from the presence of all genes.

Cautions: most main results are reported in figures with relative statements rather than numbers; perturbation results are "competitive" rather than better; GRN evaluation relies on enrichment and coherence because edge-level ground truth is lacking, which the authors acknowledge. The ablations were run on a 1M-cell blood model, not the full model.

## 5. Related work

- **[scGPT](scgpt.md)**: RegFormer reuses scGPT-style gene token + value embeddings and the GEPC objective (expression from cell embedding and gene queries), and replaces the transformer and arbitrary gene order with Mamba and GRN order.
- **[Geneformer](geneformer.md)**: also imposes an order on genes, but by expression rank within the cell; RegFormer's order comes from regulatory hierarchy and is the same for every cell.
- **[GeneMamba](genemamba.md)**: a contemporaneous Mamba-based single-cell model, a direct architectural alternative.
- **[scFoundation](scfoundation.md)**: a baseline across tasks, and the source of the DeepCDR-style drug-response evaluation used here.

## 6. Limitations and open questions

- Performance depends on the quality and completeness of the GRN prior, which is a single global, motif-derived network rather than a context-specific one; feedback loops are removed.
- Because the order is fixed by the GRN, genes outside or poorly placed in the network have arbitrary relative positions; how such genes are handled is not discussed in detail in the main text.
- The causal next-token objective implies unidirectional processing, so downstream genes inform upstream ones only indirectly; whether a bidirectional variant was tried is not stated.
- Most comparisons use the BioLLM framework with default baselines; absolute numbers are mostly in figures and supplementary data.
- Edge-level GRN accuracy against experimental ground truth is not assessed.
