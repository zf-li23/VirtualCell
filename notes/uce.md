---
node: UCE
status: done
filled: 2026-12-14
---

# UCE

> A 650M-parameter transformer that represents each cell as an expression-weighted bag of genes, each gene tokenised by the ESM2 embedding of its protein, so cells from any tissue or species, including species never seen in training, map zero-shot into one universal embedding space.

| At a glance | |
|---|---|
| Architecture | 33-layer transformer encoder; cell embedding from the [CLS] token (1,280-d) |
| Input | 1,024 expressed genes sampled with replacement in proportion to log expression; tokens are ESM2-15B protein embeddings (5,120-d, compressed by an MLP), ordered by genomic position within chromosome blocks |
| Objective | Masked binary expression prediction: from the cell embedding and a gene's protein embedding, predict whether the gene is expressed (BCE) |
| Parameters | over 650M |
| Training data | 36M cells from over 300 datasets in eight species (mostly CELLxGENE human and mouse); 24 A100-80GB GPUs for 40 days |

## 1. Problem and motivation

Existing cell representations do not carry over to new data. Integration methods such as scVI and scArches must be retrained or fine-tuned for each dataset, which changes the representation space. Gene-indexed models are tied to one species' gene list, and batch effects obscure biology across experiments. Earlier transformer models (Geneformer, scGPT) treat a cell as a text-like sequence of gene IDs, which the authors argue is both inefficient and biologically unfounded.

The goal is a truly universal embedding: map any new cell, from any tissue or species, into a fixed space with no labels, no gene selection, no training and no fine-tuning, and have that space organise cells by biology instead of by experiment.

## 2. Core idea

1. **Genes as proteins.** Each gene token is the ESM2 embedding of the protein it encodes, averaged over isoforms. Any protein-coding gene from any species with a proteome can therefore be represented without orthology mapping, which lets the model embed unseen species. This inherits the gene representation from [SATURN](saturn.md) but drops SATURN's per-task training and labels.
2. **Cell as a bag of RNA.** Expression values are not tokenised. Instead, 1,024 expressed genes are sampled with replacement, with probability proportional to `log(x+1)`, so highly expressed genes appear several times. This sidesteps value binning and per-dataset normalisation choices, at the cost of quantitative resolution.
3. **A simple self-supervised target.** Some expressed genes are masked. The [CLS] embedding, concatenated with each query gene's compressed protein embedding, goes through an MLP that predicts whether that gene is expressed. Queries are balanced between masked expressed genes and unexpressed genes. No cell-type or dataset labels are used, so whatever organisation appears in the space is emergent.

## 3. Method

### 3.1 Overview

```text
counts x_i ──► sample 1,024 expressed genes ∝ log(x+1) (with replacement; masked genes excluded)
                    │
             gene → ESM2-15B protein embedding (5,120) → MLP → 1,280
                    │
             group by chromosome (species-specific start/end tokens), sort by genomic position,
             random chromosome order, prepend [CLS]
                    │
             33-layer transformer ──► [CLS] → MLP → h_cell (1,280-d)  = UCE embedding
                                                      │
                    [h_cell ‖ MLP(p_g)] → MLP → P(gene g expressed)   (BCE on masked+ / unexpressed genes)
```

### 3.2 Input construction

Chromosome grouping and genomic ordering are metadata, not a requirement of the transformer. An ablation shows a small gain from including them, and the authors suggest future models might drop them. The context is fixed at 1,024 sampled tokens because of quadratic attention cost. Different random seeds give slightly different embeddings, while a fixed seed makes them deterministic. Feeding shuffled, unrealistic expression yields out-of-distribution embeddings instead of mapping onto real cell types.

### 3.3 Training

The mask ratio is 20%; 10% and 40% did not improve results. The loss is averaged over `N_loss` query genes per cell, half masked expressed and half unexpressed. Pretraining data are the Integrated Mega-scale Atlas (IMA): 33.9M human and mouse cells from 285 CELLxGENE Census datasets plus 2.3M cells from 28 datasets across eight species, with only minimal count filtering and no highly variable gene selection. Ablations reported in the supplement: ESM2-15B was the best of the protein language models tried, and protein-embedding tokens beat randomly initialised tokens for every species except human.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot embedding quality | Tabula Sapiens v2 (unpublished at training time; 581k cells, 27 tissues, 162 cell types), scIB metrics | Beats the next best (Geneformer) by 13.9% overall, 16.2% on bio conservation and 10.1% on batch correction; slightly better than fine-tuned scVI and scArches |
| Novel species | Green monkey, naked mole rat and chicken, never seen in training; nearest IMA cell-type centroid | Green monkey: 13 of 17 centroids nearest to the same type (17 of 17 within top 3); naked mole rat: 17 of 24 |
| Cross-species label transfer | Against SATURN and SAMap, which are trained on each species pair | UCE (zero-shot, label-free) better on 3 of 4 datasets |
| Emergent structure | Germ-layer neighbourhoods and Cell Ontology distance | 90 of 97 mesoderm centroids have mesoderm nearest neighbours; embedding distance rises with ontology tree distance up to about 5 hops |
| Atlas alignment | Tabula Sapiens v2 cell types against IMA centroids | Three-nearest-centroid matching is 65% more accurate than in log-expression space |
| Discovery case | Norn (erythropoietin-producing) cells | A logistic classifier trained on mouse kidney embeddings found Norn-like cells in other kidney datasets and in lung and heart, and examined them in IPF and COPD |

The key takeaway is that a self-supervised model with protein-based gene tokens can produce embeddings that transfer to species absent from training, without homology mapping. No earlier cell model in this lineage could do this. A few caveats. Evaluation centres on recovering expert cell-type labels, which the authors themselves call limited. The baselines are Geneformer and scGPT in zero-shot mode, while label-aware methods (SATURN, SAMap) are compared on only four datasets. Most supporting numbers sit in supplementary tables, not in the main text.

## 5. Related work

- **[SATURN](saturn.md)**: the direct predecessor from the same group. It shares the idea of representing genes by protein language model embeddings, but SATURN learns macrogenes per integration task with within-species labels, while UCE is a single pretrained, label-free, zero-shot model.
- **[Geneformer](geneformer.md)** and **[scGPT](scgpt.md)**: the transformer baselines. They tokenise gene IDs with ranks or binned values, while UCE replaces both with protein embeddings and expression-weighted sampling.
- **[TranscriptFormer](transcriptformer.md)**: a later cross-species model that also uses ESM-2 gene embeddings, but trains a generative (autoregressive gene and count) objective over a broader evolutionary range.
- **[scCello](sccello.md)**: uses UCE as its main large baseline and shows a roughly 60× smaller ontology-supervised model can beat it on most cell-type tasks.

## 6. Limitations and open questions

- Expression-weighted sampling of 1,024 genes discards fine quantitative variation and makes embeddings slightly stochastic across seeds.
- The authors say UCE does not replace batch-correction methods for known experimental confounders.
- Training data are skewed toward human, mouse and brain tissue. Fine-grained transfer to very distant species (such as Drosophila) remains hard, partly because ground-truth cell-type correspondence is itself ambiguous.
- Benchmarks centre on cell-type recovery. Perturbation response and cross-modality use are not evaluated, and the model is largely a black box.
- Hyperparameters and model size come from heuristics. The paper does not settle how much of the gain comes from the protein tokens and how much from scale; the ablations that bear on this are in the supplement, which I did not check in detail.
