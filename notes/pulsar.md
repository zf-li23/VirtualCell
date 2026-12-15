---
node: PULSAR
status: done
filled: 2026-12-14
---

# PULSAR

> A multi-scale model that stacks a new "Multicellular Transformer" on top of frozen ESM2 → UCE representations. It treats each donor's sampled cells as tokens and learns a donor embedding by masked cell modelling, then uses that embedding for disease classification, plasma-protein prediction, forecasting clinical outcomes, and simulating cytokine perturbations from donor down to gene level.

| At a glance | |
|---|---|
| Architecture | Frozen ESM2-15B (genes) → frozen UCE (cells, 1,280-d) → Multicellular Transformer encoder (8 layers, cells as tokens, [CLS] → 512-d donor embedding) + 6-layer decoder for pretraining |
| Input | A set of 1,024 UCE cell embeddings sampled from one sample (donor × dataset × tissue), unordered |
| Objective | Masked Cell Modeling: encode 15% of the cells into a donor embedding, then reconstruct masked dimensions (85%) of the other 85% of cells conditioned on it |
| Parameters | frozen ESM2-15B + UCE; trained Multicellular Transformer size not reported |
| Training data | Stage 1: 36.2M cells from 6,807 samples (53 tissues, CELLxGENE); stage 2: 8.7M blood cells from 2,588 samples; 2 A100 GPUs per stage |

## 1. Problem and motivation

Phenotypes such as disease, biomarker levels or response to a vaccine belong to a whole multicellular system, not to single cells. Single-cell foundation models stop at the cell, while patient-level models trained directly on phenotypes have far less data: data become scarcer as the physical scale grows. Pseudobulk throws away single-cell resolution, and cell-type composition vectors throw away cell state. The authors want a hierarchy that reuses strong pretrained representations at the lower scales (molecule, cell) and learns only the new multicellular layer self-supervised from many unlabeled donors. They apply it to peripheral blood (PBMCs), which reflect systemic health and are clinically accessible.

## 2. Core idea

- **Cells as tokens on top of a cell foundation model.** Each cell is first embedded by [UCE](uce.md), which itself uses ESM2 gene tokens. A permutation-invariant transformer then attends over a donor's set of cell embeddings. Working in UCE space reduces batch effects and keeps single-cell resolution, so the donor embedding reflects both composition and cell-state changes.
- **Masked Cell Modeling.** In the spirit of masked autoencoders: an asymmetric encoder and decoder, a high mask ratio (only 15% of cells visible to the encoder), and the decoder must reconstruct heavily masked embeddings of held-out cells from the donor embedding alone. The donor vector is forced to summarise the whole cell population, not just interpolate between neighbours. In stage 2 the masking is correlated: groups of co-varying UCE dimensions, found by hierarchical clustering of the covariance, are masked together.
- **Navigating across scales.** Because the decoder maps a donor embedding back to cell embeddings, and expression decoders map cells back to genes, a change at the donor level can be propagated downward. This is how cytokine perturbations are simulated.

## 3. Method

### 3.1 Overview

```text
sample (donor×dataset×tissue) ─► uniformly sample L = 1,024 cells
        │
  genes ─ ESM2-15B ─► UCE (frozen) ─► cell embeddings Z_c ∈ R^1280
        │
  split 15% visible / 85% target
        ├── visible ─► MLP ─► [CLS] + cell tokens ─► 8-layer Multicellular Transformer ─► donor emb Z_u (512)
        └── target  ─► mask 85% of dims (random in stage 1; correlated groups in stage 2)
                                   │
              [Z_u] + masked cells ─► 6-layer decoder ─► reconstruct masked dims (MSE)

downstream: Z_u ─► kNN in DONOR×EMBED │ linear / XGBoost heads │ "virtual instrument" for perturbations
```

### 3.2 Two-stage pretraining

Stage 1 covers all CELLxGENE Census samples with at least 200 cells, for broad tissue context. Stage 2 continues on blood samples only, to sharpen sensitivity to immune subsets and inter-individual variation. Both stages ran for 2,048 epochs with AdamW, a learning rate of 5e-5 and a global batch size of 192.

### 3.3 Downstream adapters

- **DONOR×EMBED**: a vector database of 2,804 labelled PBMC donors from 41 sources, queried with k = 3 nearest neighbours. An optional "aligned" model fine-tunes the encoder plus an MLP head with a margin contrastive loss on disease labels.
- **Frozen-embedding heads**: linear regression for 454 plasma proteins, and XGBoost for rheumatoid arthritis (RA) conversion and flu vaccine response.
- **Cytokine perturbation**: a learned "virtual instrument" maps baseline donor embedding plus the cytokine's protein embedding to a post-perturbation donor embedding. The decoder then reconstructs heavily masked baseline cells under the new donor context, and expression decoders map cells to genes.
- **Interpretability**: per-cell attention from the Multicellular Transformer, aggregated by cell type.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Disease classification (6 inflammation classes) | Donor-level CV over 2,804 donors | Accuracy 0.954 aligned and 0.921 zero-shot, against pseudobulk 0.893, scPoli 0.729 and cell-type composition 0.720; macro F1 0.828 aligned, against 0.677 pseudobulk and 0.084 composition |
| External cohort | 254 profiles from 6 independent datasets, no fine-tuning | Aligned accuracy 0.862 vs 0.370 for composition; macro F1 0.450 vs 0.094 |
| Plasma proteomics | 436 samples from 176 donors, 454 proteins, linear probe | Mean Spearman 0.339 vs 0.209 pseudobulk and 0.011 scPoli; 97 proteins with r ≥ 0.45 vs 43 for pseudobulk |
| RA conversion | ACPA+ at-risk cohort, 46 people (16 converters), all pre-diagnostic visits | Accuracy 0.720 / F1 0.762 vs pseudobulk 0.679 / 0.713; earliest visit 0.679 / 0.592 |
| Flu vaccine response | Sound Life cohort, 90 participants, baseline sample | Within season accuracy 0.787 / F1 0.878 (pseudobulk 0.762 / 0.863); next season 0.721 / 0.835 |
| Cytokine perturbation | 10M PBMCs, 12 donors × 90 cytokines; unseen donor / cytokine / both | Unseen donor: donor-embedding RMSE 42.5% lower than a linear instrument; unseen cytokine: on par with the donor-conditioned mean (0.234 vs 0.228); top-20 DE gene correlation 0.837–0.841 vs 0.741–0.783 for mean baselines |
| Interpretability | Attention by cell type across diseases; COMBAT COVID-19 severity | Disease-specific patterns (e.g. plasma and memory B cells in SLE); plasma, CD8 effector-memory T and NK attention rise with severity |

The result worth remembering is that a donor-level representation built on a frozen cell foundation model beats pseudobulk consistently, though not always by much, on tasks pseudobulk is usually strong at (vaccine response, RA conversion). The margin over pseudobulk is a few accuracy points in the clinical forecasting tasks, and those cohorts are small (46 and 90 people), so these numbers should be read with care. The 0.954 disease accuracy comes from the label-aligned model evaluated in-distribution. The external-cohort numbers (macro F1 0.450) are the more realistic measure. For perturbations, the model does not beat simple donor-mean baselines on unseen cytokines at the donor scale.

## 5. Related work

- **[UCE](uce.md)**: PULSAR's cellular layer. PULSAR does not retrain UCE. It relies on UCE's batch-robust, species-agnostic cell space and adds the multicellular scale on top, from the same group.
- **[SATURN](saturn.md)**: the earliest model in the same group's lineage of protein-embedding-based cell representations (SATURN → UCE → PULSAR), each moving one scale up.
- **[scPoli](https://www.nature.com/articles/s41592-023-02035-2)**: the main learned sample-embedding baseline, a conditional VAE with sample tokens. PULSAR's sample embedding comes from attention over cells, not from a learned per-sample condition vector, and needs no reference mapping step for new donors.
- **[STATE](state.md)**: also a set-of-cells transformer, but used to model perturbation transitions between cell populations rather than to learn donor-level phenotype embeddings.
- **[STACK](stack.md)**: also treats cell sets as context, but at the cell level, to produce context-aware cell embeddings and in-context generation.

## 6. Limitations and open questions

- Its quality is capped by UCE. Anything UCE's 1,024-gene sampling loses is invisible to PULSAR, and how much a better cell encoder would help is not tested here, although the design is said to be agnostic to the encoder.
- A "sample" is defined as dataset × donor × tissue, so in stage 1 the same donor can appear as several samples, and technical batch is partly confounded with sample identity.
- Clinical forecasting cohorts are small, and gains over pseudobulk are modest. The plasma proteomics and RA results come from single cohorts.
- Disease categories are coarse (six inflammation classes), and the external macro F1 is much lower than accuracy, so rare diseases remain hard.
- The perturbation pipeline chains several learned modules (instrument, decoder, expression decoder). How errors compound, and how the expression decoders are trained, is described only briefly in the main text.
