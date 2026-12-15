---
node: Teddy
status: done
filled: 2026-12-14
---

# Teddy

> A family of transformer foundation models (up to 400M parameters) pretrained on 116 million cellxgene cells, which adds supervised prediction of coarse disease, tissue, cell type and sex annotations to masked gene modelling, and is evaluated on disease-oriented benchmarks built to avoid pretraining contamination.

| At a glance | |
|---|---|
| Architecture | Bidirectional transformer encoder; two variants: TEDDY-G (Geneformer-style rank-ordered gene tokens) and TEDDY-X (scGPT-style expression-level modelling); 70M, 160M, 400M (plus smaller 10M/30M) parameters |
| Input | Up to 2,048 genes per cell after non-zero median normalisation; vocabulary of 48,308 human and mouse protein-coding and microRNA genes plus special tokens; four prepended annotation tokens (`<disease>`, `<tissue>`, `<cell>`, `<sex>`) |
| Objective | Masked language modelling (TEDDY-G: identity of the gene at a masked rank position; TEDDY-X: expression level of a masked gene) + cross-entropy on 43 coarse ontology-derived annotation labels, summed with equal weight |
| Parameters | 70M, 160M, 400M (plus smaller 10M/30M), for both TEDDY-G and TEDDY-X |
| Training data | 116M cells (cellxgene, after QC) from about 24,000 donors and 122 diseases; one epoch |

## 1. Problem and motivation

The authors are interested in disease biology for drug discovery. Existing single-cell foundation models were trained on tens of millions of cells and evaluated mostly on cell type annotation or integration, and several independent studies found that untrained models or simple baselines can match them, particularly zero-shot. The two levers explored are (1) scaling the pretraining corpus to the largest at the time, and (2) using the rich metadata in experimental data, which most models either ignore or feed only as context tokens, as supervision. The authors also wanted disease benchmarks where test data and conditions were explicitly removed from pretraining.

## 2. Core idea

1. **Annotations as supervision rather than context.** In pilot experiments, adding metadata as input context did not improve gene modelling. Instead, Teddy prepends four special tokens and trains the model to predict disease, tissue, cell type and sex labels from the masked cell. The 1,399 labels in these categories are collapsed through the cellxgene ontology into 43 broad classes (for example "immune", "renal", "neural"), both to provide weak rather than fine-grained supervision and to keep fine disease labels out of training so they can be used for evaluation.
2. **Compare the two dominant tokenisations under one recipe.** TEDDY-G uses Geneformer's ranked gene list and predicts which gene sits at a masked position; TEDDY-X keeps gene identity and predicts its expression. Training both at matched sizes on the same data isolates the effect of the representation.

## 3. Method

### 3.1 Overview

```text
cellxgene cell (QC: ≥225 counts, ≤10% mito; no 10x v1)
   │  non-zero median normalisation, top 2,048 genes
   ▼
[<disease>][<tissue>][<cell>][<sex>] + gene tokens
   TEDDY-G: genes ordered by normalised expression (rank = position)
   TEDDY-X: genes with expression values
   │  mask a subset of genes
   ▼
transformer encoder (70M / 160M / 400M)
   ├── masked positions ──► gene identity (G) or expression level (X)
   └── 4 annotation tokens ──► 43 coarse ontology classes (cross-entropy)
```

### 3.2 Objectives

- **TEDDY-G**: categorical cross-entropy over the vocabulary for the gene at each masked rank position, conditioned on unmasked genes and the annotation tokens.
- **TEDDY-X**: in the formal definition, the rank of each expressed gene is scaled to [−1, 1] (most expressed = 1) and the model predicts it under a unit-variance Gaussian likelihood. The text elsewhere describes this as following scGPT's binning.
- **Annotation loss**: four categorical losses, one per annotation token. The authors found that reweighting the two loss components did not substantially change results.

### 3.3 Training

Batch size 256, AdamW, peak learning rate 1e-4 with 10,000 warm-up steps and linear decay, one epoch over 116M cells. A relatively large weight decay (0.1) was needed to avoid loss spikes. The datasets used in downstream evaluation were removed from pretraining.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Held-out donors | 82 held-out donors with 13 fine-grained disease/normal labels; fine-tune on 70% of 524 other donors | TEDDY-G 400M accuracy 0.72, weighted F1 0.68, vs Nicheformer 0.64 / 0.56, scGPT 0.64 / 0.54; the weakest Geneformer variant 0.39 / 0.22 |
| Held-out diseases | Five diseases excluded from pretraining (CKD, Alzheimer's, gastric cancer, rheumatoid arthritis, paediatric Crohn's), balanced healthy vs diseased, donor-split 3-fold CV | Linear probe on TEDDY-G 400M embeddings: 0.95 / 0.86 / 0.70 / 0.93 / 0.72 vs logistic regression on expression 0.90 / 0.64 / 0.49 / 0.47 / 0.63; fine-tuned TEDDY-G is lower than the linear probe on three of five; within noise of Nicheformer |
| Scaling | TEDDY-G and TEDDY-X at 10M–400M | Held-out loss and downstream F1 improve with size, with diminishing returns; TEDDY-G beats TEDDY-X at every size |
| Annotation supervision | TEDDY-G/X 70M with vs without ontology labels | Supervision improves held-out-donor F1, stabilises pretraining, and does not hurt gene modelling or held-out disease performance |
| Zero-shot embedding | Gut atlas (UC, Crohn's, healthy; 536,207 cells) vs Cell2Sentence 410M | Better scIB clustering at coarse and intermediate resolution; separates CD4 and CD8 states that Cell2Sentence merges |
| In silico GATA4 knockout | 236 fetal cardiomyocytes; cosine change of gene embeddings | TEDDY-G orders housekeeping < indirect < direct targets with all four tests significant; Geneformer variants fail to separate indirect from direct; Nicheformer does not separate direct targets from housekeeping genes; scGPT shows no separation |

The finding most worth remembering is that the strongest held-out disease results came from a linear probe on frozen TEDDY-G embeddings rather than from fine-tuning, and that even then gains over a linear baseline vary widely across diseases. The authors acknowledge that held-out disease classification may be limited by label noise: cells are labelled by the donor's status, not by whether each cell is affected.

Cautions: the held-out-donor comparison is a single benchmark designed by the authors; the GATA4 analysis is a single perturbation; comparisons with Nicheformer, trained on a similar data volume, are often within noise.

## 5. Related work

- **[Geneformer](geneformer.md)**: TEDDY-G adopts its rank-value encoding and masked gene prediction, and its GATA4 in silico knockout benchmark.
- **[scGPT](scgpt.md)**: TEDDY-X follows its idea of modelling expression levels alongside gene identity; scGPT is a baseline throughout.
- **[Nicheformer](nicheformer.md)**: trained on a comparable corpus (110M cells, dissociated and spatial); the strongest non-Teddy baseline, and roughly tied on unseen diseases.
- **[scMulan](scmulan.md)**: also uses metadata during pretraining, but as generated tokens in a c-sentence; Teddy uses coarse metadata as supervised targets while keeping a masked encoder.

## 6. Limitations and open questions

- The description of TEDDY-X is inconsistent: the text says it follows scGPT's binning, while the formal objective is a Gaussian regression on scaled within-cell ranks. Which one was used is unclear from the paper.
- Collapsing labels to 43 broad classes is a design choice to avoid distortion from fine labels; how much finer supervision would help or hurt is not tested.
- Gains on held-out diseases are modest and uneven, and the fine-tuned model is often worse than a linear probe, suggesting fine-tuning recipes or the task itself need work.
- Masking ratio and model depth/width per size are left to the appendix and not detailed in the main text.
- Only one epoch of training was used for all sizes; whether more epochs or more data would change the TEDDY-G vs TEDDY-X ranking is open.
