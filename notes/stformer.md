---
node: stFormer
status: done
filled: 2026-12-14
---

# stFormer

> A single-cell transformer with an added cross-attention layer through which a cell's genes attend to ligand genes expressed by its spatial neighbours, plus a log-proportion attention bias that lets it learn at cell-type resolution from deconvolved Visium spots.

| At a glance | |
|---|---|
| Architecture | 6 transformer blocks, each self-attention (centre-cell genes) → cross-attention (to niche ligand genes) → FFN; d = 768, 12 heads, FFN 3,072 |
| Input | Non-zero genes of the centre cell (symbol + value embeddings from scFoundation's encoders) and non-zero genes among 986 curated ligands in niche cells (separate encoders); for Visium, cell-type-resolved profiles from cell2location plus cell-type proportions |
| Objective | Mask 15% of centre-cell genes and regress their values with MSE |
| Parameters | not reported |
| Training data | About 4.1M cell-type-level samples from 75 human Visium datasets (432 sections, CROST); 2 epochs, about 10 days on 4 RTX 3090s |

## 1. Problem and motivation

Single-cell foundation models capture intracellular gene interactions only, but transcription is also driven by signals from the microenvironment, most commonly ligands from neighbouring cells binding receptors. Spatial data contain this information, yet the most abundant whole-transcriptome spatial resource, 10x Visium, measures 55 µm spots containing several cells, which does not fit a single-cell model. The authors want a model that adds intercellular signalling to a single-cell transformer and can still be pretrained on Visium.

## 2. Core idea

Make the intercellular channel explicit and biologically narrow. Instead of feeding all genes of neighbouring cells, stFormer feeds only ligand genes from the niche, and lets every gene of the centre cell cross-attend to them. The model's gene embeddings thus become conditioned on what signals the cell is receiving.

For Visium, each spot is deconvolved with cell2location into cell types, their proportions and cell-type-specific expression. Assuming cells of one type within a spot share expression, and that every cell's niche is the spot itself, cross-attention over all individual cells in the spot is mathematically equal to cross-attention over the cell-type profiles with an additive bias of log(proportion) on the attention logits. Each (spot, cell type) becomes a training sample whose "centre cell" is that cell type and whose niche is all cell types in the spot. This turns spot data into an approximately single-cell learning problem without knowing cell counts.

## 3. Method

### 3.1 Overview

```text
single-cell ST: centre cell + niche (cells within radius)    Visium: spot ──cell2location──> cell types t, proportions p_t, profiles
       │                                                                     │
centre-cell non-zero genes ──> symbol + value emb (scFoundation encoders)    centre = one cell type; niche = all types in spot
niche ligand genes (986 ligands) ──> separate symbol + value emb
       │
6 × [ self-attention over centre-cell genes
      cross-attention: centre genes (Q) → niche ligand genes (K, V)  (+ log p_t bias on Visium)
      FFN ]
       │
gene embeddings ──> MLP ──> masked values (MSE)        cell embedding = pooled gene embeddings
single-cell mode (scRNA-seq): skip cross-attention
```

### 3.2 Ligand vocabulary and niche definition

The vocabulary (19,264 genes) is scFoundation's; 986 ligands appear in at least two of seven ligand–receptor databases. For Visium the niche radius is the spot radius; for single-cell spatial data a user option "max number of niche cells" m sets the radius as the largest one giving every cell at most m neighbours.

### 3.3 Pretraining and downstream use

Pretraining masks 15% of centre-cell genes and predicts values with a three-layer MLP. Downstream classifiers (cell type, gene function) are three-layer MLPs on cell or gene embeddings, typically fine-tuning only the last two transformer layers. In silico perturbation lowers chosen genes' expression and measures the change in gene or cell embeddings.

## 4. Results

The comparison model throughout is scFoundation.

| Task | Setting | Main result |
|---|---|---|
| Scaling | Masked-loss on 0.5% held-out samples | Train and test losses follow power-law decay with sample count; a 2.4M-sample, less diverse corpus gives lower clustering NMI at all sizes |
| Batch correction (single-cell mode) | scRNA-seq, 8 patients + 3 controls | Higher ASW_batch than scFoundation with comparable cell type separation |
| Cell clustering | Held-out myocardial Visium section | NMI 0.941, ARI 0.961 after pretraining; zero-shot initially below scFoundation, above it after self-supervised fine-tuning on the section |
| Cell type prediction | CosMx pancreas (whole-transcriptome panel), 5-fold CV, balanced classes | Accuracy rises then plateaus with niche size; stFormer-4.1M beats scFoundation at all settings; held-out FOV accuracy 88.6% vs 84.4% (m = 20) |
| Gene function prediction | Fibrotic myocardium Visium | TGF-β pathway AUROC 0.90 vs 0.60; TNF-α via NF-κB AUROC 0.93 vs 0.80, AUPRC 0.92 vs 0.81 |
| In silico perturbation | Ischemic myocardium Visium, lower WNT ligands/receptors in cardiomyocytes | WNT target genes shift significantly more than random genes; housekeeping genes less; joint ligand + receptor knock-down stronger than either |
| Case studies | MERFISH developing cortex; CosMx liver tumour | Niche-averaged embeddings recover cortical layers; ligand perturbation ranks HLA-A, B2M, HLA-DRA, HLA-DRB1 among top regulators of T cell embeddings |

The interesting contribution is the derivation that turns deconvolved spots into a biased cross-attention, making Visium usable for a cell-level model, together with the ligand-only cross-attention that makes perturbation of signalling genes a natural query. The evaluation is narrow: almost every comparison is against scFoundation alone (whose encoders and vocabulary stFormer reuses), with no spatial foundation model baselines, and most tasks use one section or dataset. The WNT perturbation result is a consistency check (targets move more than random genes) rather than validation against measured perturbation data.

## 5. Related work

- **[scFoundation](scfoundation.md)**: stFormer borrows its gene vocabulary and symbol/value encoders and uses it as the sole baseline; stFormer adds niche cross-attention and Visium-specific biasing.
- **[cell2location](https://doi.org/10.1038/s41587-021-01139-4)**: supplies the cell-type proportions and expression profiles on which the biased cross-attention depends.
- **[Nicheformer](nicheformer.md)**: also pretrains on spatial data but without any neighbour input; stFormer conditions each cell on neighbours' ligand expression.
- **[AIDO.Tissue](aido-tissue.md)** and **[OmniCell](omnicell.md)**: put all genes of neighbouring cells into one self-attention sequence; stFormer restricts the neighbour channel to ligands via cross-attention, which is cheaper and more interpretable but ignores non-ligand neighbour signals.
- **[scGPT-spatial](scgpt-spatial.md)**: an alternative way to use Visium-scale spot data, keeping spots as units rather than deconvolving them.

## 6. Limitations and open questions

- The Visium formulation rests on two strong assumptions (homogeneous expression within a cell type in a spot; niche equals spot) and on cell2location's accuracy and the quality of paired single-cell references.
- Only ligands are passed from neighbours; receptor-side context in neighbours, contact-dependent signalling and non-ligand paracrine effects are ignored, and the ligand list is a fixed database consensus.
- Pretraining data are human Visium only, and the corpus is small (about 4.1M samples) relative to single-cell models; zero-shot clustering lags scFoundation until fine-tuning.
- Baselines are limited to scFoundation; no comparison with other spatial models.
- Single-cell spatial evaluation uses whole-transcriptome CosMx and a 960-gene MERFISH panel; how well niche ligand input works with small panels that miss most ligands is unclear.
