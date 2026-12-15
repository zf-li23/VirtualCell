---
node: CellVQ
status: done
filled: 2026-12-14
---

# CellVQ

> A ~500M-parameter encoder–quantiser–decoder foundation model that passes cell and gene embeddings through a vector-quantisation "single-cell discretization" module, so each cell gets a discrete code from a 65,536-entry codebook; the codes are meant to absorb batch heterogeneity and to make cell states nameable and inspectable, with a separate graph model (CellVQ-Graph) for downstream analysis.

| At a glance | |
|---|---|
| Architecture | 12-layer transformer encoder → Single-Cell Discretization (SCD, SoftCVQ vector quantisation, codebook 2^16) → 6-layer Performer decoder → ZINB head; plus the lightweight CellVQ-Graph (graph attention) for analysis |
| Input | 50–80% of a cell's genes, randomly sampled; each = expression embedding + gene ID embedding + learnable Gene Ontology embedding; a [Count] token for total expression |
| Objective | ZINB likelihood of the non-sampled genes (plus some non-expressed genes) decoded from SCD gene embeddings and the SCD cell embedding ("cell–gene prompt"); cell property classification (type, tissue, age, sex, disease) from the SCD cell embedding |
| Parameters | ~511M (reported as 500M–513M in different places) |
| Training data | Over 68M single cells |

## 1. Problem and motivation

The authors argue that single-cell foundation models (scBERT, scGPT, scFoundation, scPRINT) generalise poorly in practice for three reasons: extreme sparsity, heterogeneity across institutes, protocols and normalisations, and poor interpretability of high-dimensional continuous embeddings. Their goal is a model whose representation is robust to batch differences and easy for biologists to read.

## 2. Core idea

1. **Discretise the cell.** After the encoder, a cell embedding (max-pooled from gene embeddings) is quantised by SoftCVQ: each of 2^16 binary codes is mapped by an MLP to a codebook vector, and the continuous embedding is softly aligned to them with a temperature that anneals toward one-hot. The result is a cell code (an integer identifier) and an SCD cell embedding. Gene embeddings are quantised the same way. Because cells from different batches must map onto the same finite codebook, the authors argue that the quantiser removes much of the heterogeneity.
2. **Decode from the codes only.** The decoder sees genes with expression zeroed, with their SCD gene embeddings inserted as prompts and the SCD cell embedding placed at the [Count] position. It must reconstruct the expression of genes that were not sampled, under a ZINB likelihood. Everything the decoder knows about the cell passes through the quantised representation.
3. **Make codes analysable.** CellVQ-Graph builds a knowledge graph with cells, genes, chromatin regions and textual properties (tokenised with the BioGPT tokenizer) as nodes, and uses graph attention so attention weights can be read as gene–state or property–state importance. Cells sharing a code form a "state"; genes sharing a code are treated as connected.

## 3. Method

### 3.1 Overview

```text
cell (normalised, log1p) + [Count]
   │  sample 50–80% of genes
   ▼
emb_expr(e) + emb_geneID(p) + W_A·A_GO (learnable GO matrix)
   ▼
12 × transformer encoder ──► gene embeddings ──max-pool──► cell embedding
   ▼                                       ▼
SCD (SoftCVQ, 2^16 codes): SCD gene embeddings      SCD cell embedding + cell code
   │                                       ├──► property heads (type, tissue, age, sex, disease)
   ▼                                       ▼
decoder input: all genes with expr = 0, SCD gene embeddings as prompts, SCD cell emb at [Count]
   ▼
6 × Performer ──► ZINB(π, r, p) ──► loss on non-sampled genes + some non-expressed genes
```

### 3.2 Downstream protocol

All prediction tasks are reported as zero-shot in the sense that the CellVQ backbone is frozen: embeddings feed K-means (clustering), a linear classifier (annotation, properties), SCAD (drug sensitivity classification), DeepCDR (IC50), GEARS (genetic perturbation) and an MLP with Uni-Mol drug embeddings (drug perturbation). CellVQ-Graph is trained per dataset on top of CellVQ embeddings for the analysis tasks.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Clustering | Pancreas, Zheng68K, Segerstolpe; K-means on embeddings vs raw, GeneCompass, scBERT, UCE, CellFM, scGPT, scFoundation | Pancreas NMI 0.9424, ARI 0.9492 (others NMI < 0.89, ARI < 0.77); Segerstolpe ahead by 0.23 NMI and 0.30 ARI |
| Annotation (linear probe) | Same three datasets | Accuracy 0.88 / 0.90 / 0.85, ahead of the next method by 0.20–0.26 accuracy |
| Property prediction | Held-out set with age, disease, sex, tissue | Higher accuracy than all baselines; scGPT and scFoundation below raw expression |
| Drug sensitivity (SCAD) | Sorafenib, PLX4720-451Lu, NVP-TAE684, Etoposide | AUC 0.88 / 0.77 / 0.83 / 0.76, best on all four |
| Cancer drug response (DeepCDR) | Bulk cell lines, IC50 | Mean Pearson 0.923 vs scFoundation 0.878, scGPT 0.852, DeepCDR 0.780 |
| Genetic perturbation (GEARS) | Adamson, Norman, Dixit | Pearson delta 0.631 / 0.451 / 0.444 vs scFoundation 0.564 / 0.388 / 0.256 and CellFM 0.483 / 0.376 / 0.243; a linear model is competitive on the small Dixit set |
| Drug perturbation | OP3 PBMC dataset with Uni-Mol drug embeddings | MSE 0.087, PCC-DE 0.945, Pearson delta 0.478 vs scFoundation 0.267 and CellOT 0.268 |
| Analysis with CellVQ-Graph | Brain, pancreas, pretraining sample | Codes split oligodendrocytes into three states with distinct marker-like genes (PCDH9, ANK3/FTX); tissue gets the largest property attention, age and sex little |

The margins reported are unusually large across almost every task (for instance 0.2–0.3 absolute in linear-probe annotation accuracy over all other foundation models). The most distinctive contribution is conceptual: a discrete code per cell as both a regulariser against batch effects and a handle for interpretation.

Cautions: margins of this size against well-established baselines deserve independent replication; the clustering and annotation benchmarks use three datasets; baseline embeddings are all used frozen, which disadvantages models that are designed to be fine-tuned; the gene–gene "interactions" from shared codes and the state-level gene stories are qualitative.

## 5. Related work

- **[scFoundation](scfoundation.md)**: closest architectural relative, with a transformer encoder on a subset of genes, a Performer decoder over all genes, and a total-count token; CellVQ inserts a quantisation bottleneck between them and replaces regression with ZINB.
- **[scGPT](scgpt.md)**: the main gene-token generative baseline in every task.
- **[scPRINT](scprint.md)**: shares the ZINB expression decoder and multi-label cell property prediction during pretraining.
- **[CellTok](celltok.md)**: also quantises each cell into discrete codebook tokens (via a VQ-VAE), but to place them in an LLM vocabulary alongside text, whereas CellVQ uses the codes as a bottleneck and analysis handle inside a single-cell model.

## 6. Limitations and open questions

- The paper does not make clear how many of the 65,536 codes are actually used, how stable a cell's code is across runs or batches, or how codes relate to annotated cell types quantitatively; batch-correction evidence is in supplementary material not available here.
- Parameter count is stated inconsistently (500M, 511M, 513M), and the composition and sources of the 68M-cell corpus are not described in the main text.
- Defining gene–gene connections as "sharing the same code" is a coarse criterion; there is no comparison with ground-truth networks in the main text (a CollecTRI comparison is mentioned for the supplement).
- Pretraining is scRNA-seq only; scATAC-seq is handled by fine-tuning, and joint multi-omic pretraining is future work.
- Frozen-embedding protocols for all baselines may understate the baselines' performance compared with their recommended fine-tuning recipes.
