---
node: Cell-GraphCompass
status: done
filled: 2026-12-14
---

# Cell-GraphCompass

> Models each cell as a graph of its genes, with node features (gene ID, binned expression, BioBERT text embedding) and prior-knowledge edges (TF–target, co-expression, chromosomal proximity), and pretrains a GNN + transformer stack on 50M human cells with masked expression prediction.

| At a glance | |
|---|---|
| Architecture | Encoders for node and edge features → 3 message-passing GNN layers → 12-layer transformer (8 heads, hidden 512) → task decoders; a global cell node connected to every gene node |
| Input | Per-cell graph of up to 1,200 genes sampled from 10,000 HVGs; nodes = gene ID + binned log expression + BioBERT embedding of the NCBI gene summary; edges = TF–TG, co-expression (r > 0.6), chromosome position |
| Objective | Mask 40% of expression values and predict them from the remaining 60% and the cell node |
| Scale | 50M human cells (scCompass-h50M); a separate mouse variant pretrained on 20M single cells and then 300k bulk samples for knockout prediction; total parameter count not stated in the main text |

## 1. Problem and motivation

Single-cell foundation models from [scBERT](scbert.md) to [scGPT](scgpt.md), [scFoundation](scfoundation.md) and [GeneCompass](genecompass.md) are transformers that treat a cell as a "sentence" of genes. Genes in a cell have no natural order, and these models learn only from expression profiles, ignoring the large body of curated knowledge about gene function and gene–gene relationships. The authors argue that a graph is the more natural structure for a cell, and that adding prior knowledge should help performance and reduce dependence on data quality.

## 2. Core idea

Represent the cell as a graph whose nodes are its genes and whose edges come from external knowledge, then let local message passing (the GNN) and global attention (the transformer) work together.

- **Six feature types.** Three are node features: gene vocabulary ID, binned expression, and a BioBERT embedding of the gene's NCBI text description. Three are edge types: TF–target-gene regulation, gene co-expression above a correlation threshold of 0.6, and chromosomal position relationships. The knowledge base covers 44,858 genes, about 1.25M TF–TG pairs and about 2.17M positional pairs.
- **GNN then transformer.** The GNN propagates information along the knowledge edges for local context, and the transformer adds long-range interactions the sparse graph lacks.
- **A global cell node** linked to all gene nodes explicitly holds the cell state and serves as the cell embedding.

This is a "knowledge-informed" step beyond GeneCompass, from the same broader group. GeneCompass injected priors into a transformer's token embeddings, while Cell-GraphCompass injects them as graph topology.

## 3. Method

### 3.1 Overview

```text
cell counts ─► normalise (10k) + log1p ─► 10,000 HVGs ─► sample 1,200 expressed genes ─► bin values
                                                                     │
  knowledge base ─► node feats: gene ID │ binned expr │ BioBERT(NCBI summary)
                └─► edge feats: TF–TG │ co-expression (r>0.6) │ chromosome position
                                                                     │
                             encoders ─► 3 GNN layers (message passing with edge features)
                                                                     │  + global cell node
                                         12-layer transformer (8 heads, d=512)
                                                                     │
                     decoders: masked expression │ cell embedding │ classifier │ perturbation │ knockout
```

### 3.2 Graph construction

During pretraining only nonzero genes become nodes, sampled from the dataset's HVGs according to expression. In downstream tasks the HVGs are used directly with their full expression values. Value binning follows the scGPT style. In the released code, the GNN is a custom message-passing layer whose message MLP takes both endpoint embeddings plus the edge embedding, and several decoders mirror scGPT's (masked-value and cell-embedding-based expression decoders).

### 3.3 Pretraining and fine-tuning

Pretraining masks 40% of expression values. For batch integration, fine-tuning continues the same self-supervised objective on the target dataset. Annotation adds a classifier, and perturbation prediction follows the GEARS setting. For bulk knockout prediction, a mouse model goes through two transfer steps: pretraining on 20M mouse single cells, further pretraining on 300k mouse bulk RNA-seq samples, then fine-tuning on more than 3,300 bulk knockout experiments. Its two-step decoder first decides "changed or unchanged" and then "up or down", to cope with roughly 4% positive classes.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Gene-level zero-shot | Six gene classification datasets (dosage sensitivity, chromatin and network dynamics) using vocabulary embeddings, 5-fold CV; against gene2vec, BioBERT and random | Best on all six |
| Gene–gene interaction | Eight STRING / ChIP-seq datasets, cosine similarity of embeddings, EPR and AUPR | Best across all eight |
| Batch integration | Perirhinal cortex, PBMC 10k, COVID-19 (18 batches), human pancreas (9 batches); fine-tuned and zero-shot against Geneformer, scGPT and scFoundation | Highest scores in both settings; the zero-shot results were only slightly below fine-tuned ones |
| Cell type annotation | MS (healthy→patient), myeloid (cross-cancer), pancreas (cross-dataset), lung (144 subtypes) | Best results, especially with linear probes on frozen embeddings, where only CGCompass reached satisfactory accuracy; above 90% per-class accuracy for most MS types |
| Single-cell perturbation | Norman (unseen conditions), Adamson, Dixit; against GEARS and scGPT | Beats both on MSE/correlation metrics, with a large margin on the small Dixit set |
| Controlled comparison | Geneformer, scGPT and CGCompass all retrained on the same 5M-cell subset | CGCompass best on integration, annotation and perturbation after fine-tuning |
| Bulk knockout direction | Mouse, 3-class and 5-class | A plain transformer predicts "unchanged" for everything (95% accuracy, about zero on DE genes); CGCompass finds the most DE genes, with about half of its up/down calls correct |

The controlled same-data comparison and the ablations (removing the graph, removing pretraining, dropping each knowledge feature) are the most informative parts, because they separate architecture from corpus. Still, nearly all numbers sit in supplementary tables and the main text reports mostly rankings, so effect sizes are hard to judge from the paper body. Several baselines (Geneformer and scGPT in zero-shot mode) are known to be weak there, and the perturbation evaluation does not include the simple linear baselines the authors themselves mention in the discussion.

## 5. Related work

- **[GeneCompass](genecompass.md)**: same research ecosystem and pretraining corpus family (scCompass). GeneCompass adds prior knowledge as token-level embeddings in a transformer; Cell-GraphCompass turns the knowledge into a graph and adds a GNN in front of the transformer.
- **[scGPT](scgpt.md)**: a direct baseline whose value binning, masked-expression pretraining and decoder design the model largely follows. The main change is the graph front end.
- **[GEARS](https://www.nature.com/articles/s41587-023-01905-6)**: also a GNN for perturbation, but it builds a gene graph from co-expression and GO shared across all cells. Cell-GraphCompass builds a per-cell graph with expression-dependent nodes and is pretrained.
- **[UCE](uce.md)** / **[TranscriptFormer](transcriptformer.md)**: take the opposite approach to prior knowledge. They inject it only through protein-sequence embeddings of genes, not curated interaction graphs.

## 6. Limitations and open questions

- Transcriptomics only. The authors list multi-omics and stronger text models than BioBERT (GenePT-style) as future work.
- The main text reports almost no absolute metric values. Exact numbers, GNN equations and hyperparameters are deferred to supplementary methods and tables, which were not available in the text I read.
- Curated graphs carry their own biases: TF–TG databases favour well-studied genes, and the co-expression threshold of 0.6 is fixed. How sensitive the model is to graph quality, beyond per-feature ablations, is unclear.
- Cells are truncated to 1,200 sampled genes from HVGs, so lowly expressed genes outside the HVG set never enter the graph.
- The total parameter count and compute budget are not stated in the main text.
