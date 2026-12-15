---
node: scLong
status: done
filled: 2026-12-14
---

# scLong

> A ~1B-parameter model that attends over all 27,874 genes of a cell, including lowly expressed and unexpressed ones, by splitting genes into a top-4,096 high-expression group (large Performer) and the rest (mini Performer) before a full-length Performer, with gene embeddings from a GCN over a Gene Ontology graph.

| At a glance | |
|---|---|
| Architecture | Dual Performer contextual encoder: large Performer (42 layers, 32 heads, hidden 1,280) on the top 4,096 genes, mini Performer (2 layers, 8 heads, hidden 200) on the remaining ~23,800, then a full-length Performer (2 layers) over all genes |
| Input | 27,874-gene vector (≈20,000 protein-coding + 8,000 non-coding); token = MLP expression embedding + GO-GCN gene embedding (initialised from Gene2Vec) |
| Objective | Masked value reconstruction: 15% of non-zero values masked, regression on masked genes via gene-specific MLPs |
| Parameters | about 1B |
| Training data | About 48 million human cells from CELLxGENE, Cell Blast and HCA; 35 GPU-days on A100s |

## 1. Problem and motivation

Prior foundation models apply attention only to a few thousand highly expressed genes (2,048 in [Geneformer](geneformer.md) and [scFoundation](scfoundation.md), 2,000 in [scGPT](scgpt.md), 1,536 in [UCE](uce.md)). The authors argue that lowly expressed genes, including many regulators that act as switches or modulators, matter for regulatory networks, rare cell types and condition-specific pathways, so excluding them yields incomplete models. They also note that most models learn only from expression patterns and ignore structured gene knowledge such as the Gene Ontology (GO). scLong targets both gaps.

## 2. Core idea

- **Whole-transcriptome attention with unequal capacity.** Genes are sorted by expression in each cell. The top 4,096 (where most information lies) go through a deep, wide Performer; the long tail of low and zero-expressed genes goes through a tiny Performer; a final shallow Performer lets all 27,874 positions attend to one another. This spends parameters where information is dense while still letting low-expression genes contribute context.
- **Zeros are tokens, too.** Unexpressed genes are kept as inputs with value 0 and get learned representations, on the reasoning that a zero is a reasonable approximation for genuinely low expression.
- **GO-informed gene identity.** A gene graph links genes whose GO annotation sets overlap (Jaccard index, following GEARS); a GCN over this graph, initialised with Gene2Vec vectors, produces each gene's identity embedding.

## 3. Method

### 3.1 Overview

```text
cell → 27,874-dim vector (zeros kept), log1p, rescaled so max = 10
   │
token_i = MLP(x_i) + GCN_GO(gene_i)        (masked values → [MASK] vector)
   │ sort by expression
   ├─ top 4,096 genes  → large Performer (42 layers, 1,280-d) → 200-d
   └─ other ~23,778    → mini Performer  (2 layers, 200-d)    → 200-d
   ▼
full-length Performer over all 27,874 positions (2 layers, 200-d)
   │
   ├─ pretraining: gene-specific MLP → masked value (regression)
   └─ downstream: per-gene representations → task heads
```

### 3.2 Data and gene list

Around 1,600 datasets (over 60 million cells) were downloaded and filtered to human datasets with at least 1,000 genes and known normalisation. The gene list is the union of the 20,000 most frequently detected genes, all protein-coding genes, all GO genes and all Gene2Vec genes, deduplicated via Ensembl IDs to 27,874. Cells with fewer than 300 non-zero values were dropped. Only 9.37% of the 48M cells have non-zero values among the low-expression genes outside the top group (about 2,514 such genes per cell on average).

### 3.3 Pretraining

15% of non-zero values are masked (BERT's ratio) and predicted from the rest. Training ran 5 epochs on A100 80 GB machines with per-GPU batch size 1 and gradient accumulation, cosine annealing with restarts (first cycle 5e-5 to 1e-6), for a total of 35 GPU-days.

### 3.4 Downstream adaptation

Per-gene representations are combined with task modules: GEARS's perturbation encoder and decoder for genetic perturbations; a drug-graph GCN with cross-attention for chemical perturbations (L1000); DeepCDR-style heads for drug response; DeepDDS-style heads for synergy; DeepSEM for GRN inference; frozen embeddings for zero-shot batch integration.

## 4. Results

All comparisons use five seeds and Benjamini-Hochberg-corrected t-tests.

| Task | Setting | Main result |
|---|---|---|
| Genetic perturbation | Norman (5,045 genes, 236 conditions) | Seen 0/1 Pearson 0.625 vs. scFoundation 0.581, scGPT 0.577, Geneformer 0.576, GEARS 0.561, UCE 0.530; Seen 0/2 MSE 0.170 vs. Geneformer 0.185 (not significant), scFoundation 0.190, scGPT 0.199, GEARS 0.218 |
| Chemical perturbation | L1000 subset (7 cell lines, 978 genes, 810 drugs) vs. DeepCE and foundation models | Better on RMSE, Spearman, Pearson, Pos-P@100, Neg-P@100 (all P < 0.04) |
| Cancer drug response | IC50 prediction vs. DeepCDR, linear model, foundation models | Pearson 0.878 vs. Geneformer 0.852, scGPT 0.841, linear model 0.746 |
| Drug synergy | vs. DeepDDS, random forest, foundation models | AUROC 0.652 vs. DeepDDS 0.604, UCE 0.603, scFoundation 0.593, random forest 0.533 |
| GRN inference | DeepSEM framework, 17,735 genes | AUPR 1.35 vs. scGPT 1.17, Geneformer 1.12, DeepSEM 1.11, UCE 1.10, GENIE3 1.08, scFoundation 1.04, GO graph alone 1.02 |
| Zero-shot batch integration | Pancreas data, batch ASW | 0.96 vs. scGPT 0.89, HVG 0.89, scVI 0.85, UCE 0.83, scFoundation 0.71, raw 0.70, Geneformer 0.62 |
| Ablations | Remove or randomise low-expression genes / GO graph | GRN AUPR drops from 1.35 to 1.11 (w/o LEG), 1.10 (random LEG), 1.12 (w/o GO, random GO); batch ASW 0.96 → 0.88–0.93 |

The notable result is the ablation evidence that low-expression genes and GO knowledge both help, especially for GRN inference. Caveats: margins over strong foundation models on perturbation tasks are a few hundredths, the zero-shot integration metric reported is batch mixing only (no biological conservation score is quoted in the main text), and the paper does not evaluate cell type annotation, where most competing models report results.

## 5. Related work

- **[scFoundation](scfoundation.md)**: also models the full gene vector with continuous values and a Performer component, but encodes only non-zero genes in the main encoder; scLong instead keeps every gene in attention and allocates capacity by expression rank.
- **[scBERT](scbert.md)**: the earliest Performer-over-all-genes design; scLong scales the idea to ~1B parameters and replaces gene2vec with GO-GCN embeddings (still initialised from Gene2Vec).
- **[GEARS](https://www.nature.com/articles/s41587-023-01905-6)**: source of the GO-based gene graph construction and the perturbation-prediction framework used downstream.
- **[GeneCompass](genecompass.md)**: another way of injecting prior knowledge (GRN, promoter, family, co-expression embeddings) into gene tokens, within a top-2,048 context.
- **[AIDO.Cell](aido-cell.md)**: a contemporaneous full-transcriptome model that uses dense attention over 19,264 genes rather than a tiered Performer design.

## 6. Limitations and open questions

- The authors acknowledge high compute demands, reliance on static GO relationships, and possible sensitivity to the high/low-expression threshold (fixed at 4,096) in the dual encoder.
- Only non-zero values are masked during pretraining, so the model never learns to predict zeros even though they are part of the input; how much the ~23,800 low-expression positions contribute for the >90% of cells with no non-zero genes there is unclear.
- Almost all parameters sit in the large encoder for the top 4,096 genes; the low-expression path has only 2 + 2 small layers, so "attention across all genes" is shallow.
- How the per-cell embedding for zero-shot integration is pooled, and biological conservation metrics for that task, are not given in the main text.
- Expression values are rescaled so each cell's maximum is 10, which discards absolute scale; the effect of this choice is not examined.
