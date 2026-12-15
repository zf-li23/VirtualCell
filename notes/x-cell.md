---
node: X-Cell
status: done
filled: 2026-12-14
---

# X-Cell

> Predicts the transcriptomic response to a gene knockdown by letting a set-level diffusion transformer refine a control cell set into a perturbed one over a few masked-diffusion steps, with the perturbed gene described by six prior-knowledge embeddings injected through cross-attention, trained on a new 25.6M-cell genome-wide CRISPRi Perturb-seq compendium (X-Atlas/Pisces) and scaled to 4.9B parameters.

| At a glance | |
|---|---|
| Architecture | Transformer over gene tokens for a set of 64 cells, with a cross-attention block every third layer (and the last) attending to prior-knowledge embeddings. X-Cell: 12 layers, d=512, 55M parameters, initialized from scGPT. X-Cell-Ultra: 34 layers, d=2560, 4.87B parameters, LLaMA-style (RMSNorm, SwiGLU, QK-Norm, tied output embedding), trained from scratch |
| Input | A set of control cells (log1p CP10K expression, up to 4,000 genes per minibatch from up to 19,408 protein-coding genes), a diffusion mask marking which genes already carry perturbed values, and the perturbed gene as six embeddings (ESM-2, STRING, GenePT, DepMap, JUMP Cell Painting, plus the scGPT-style gene identity embedding) |
| Objective | Distribution matching of the predicted and observed perturbed cell sets (energy-distance MMD) plus fold-change and per-gene concordance terms, delta-norm penalty, contrastive loss and prior reconstruction; masked-diffusion style training with 25/50/75/100% of genes revealed |
| Parameters | 55M (X-Cell), 4.87B (X-Cell-Ultra) |
| Training data | X-Cell: more than 10M cells, 36,816 perturbation-context conditions (4 screens). X-Cell-Ultra: more than 20M cells, 151,180 conditions (7 screens) |

## 1. Problem and motivation

Models of perturbation response often fail to beat simple baselines such as the mean effect of the same perturbation or the same context, and they struggle on unseen perturbations or cell types. The authors give two reasons. First, most single-cell foundation models are trained on observational atlases, which carry co-expression rather than causal, interventional signal. Second, regulatory causality depends on the cellular context, so a model needs interventional data from many contexts, and scaling parameters alone (language-model-based or foundation-model scaling) has not given consistent gains.

Their response is on the data side as well as the model side: generate a much larger and more diverse genome-wide CRISPRi Perturb-seq resource, then train a model that can use it and also make use of prior knowledge about the perturbed gene.

## 2. Core idea

1. **Interventional data at scale across contexts.** X-Atlas/Pisces has seven genome-scale CRISPRi screens (HCT116, HEK293T, HepG2, iPSC, resting and CD3/CD28-stimulated Jurkat, and a multi-lineage differentiating iPSC screen with 10 annotated cell types), 25.6M perturbed cells, 16 cellular contexts and over 152,000 perturbation-context conditions. Median target knockdown was 78.7%. The authors show that adding screens increases recall of CORUM complexes and STRING interactions, and that for a fixed cell number, spreading across contexts recovers more than sampling one context deeply.
2. **A diffusion language model over cell sets with cross-attention to priors.** The model reads a set of control cells and outputs the perturbed set. Training randomly reveals 25-100% of genes with their true perturbed values (a binary diffusion mask tells the model which), and inference starts from the control and refines in four cumulative steps, accepting 25% more predicted genes each time. This gives iterative coarse-to-fine refinement; on the held-out iPSC set, Pearson delta rose and MAE fell across the four steps. The perturbed gene is not a one-hot label but six embeddings from text, protein, network, essentiality and imaging sources, so the model can reason about genes it has no perturbation data for in the new context.

## 3. Method

### 3.1 Overview

```text
 control cell set (64 cells, log1p CP10K)       perturbed gene X
   gene id emb + value MLP + diff-mask emb        ESM-2 / STRING / GenePT / DepMap /
   (+ [CLS])                                      JUMP-CP / scGPT gene emb  -> MLP -> d
        |                                                   |
        v                                                   |
   self-attention x3 --> cross-attention (to 6 priors) <----+   (repeated; every 3rd layer + last)
        |
        v
   per gene: [h_g ; h_CLS] -> 3-layer MLP -> expression (tied embedding in Ultra)
        |
   inference: T = 4 steps, reveal 25% / 50% / 75% / 100% of predicted genes, re-feed
        v
   predicted perturbed cell set  <--MMD + CCC + ...-->  observed perturbed set
```

### 3.2 Set-level diffusion training

Each sample is a set of 64 cells. A fraction alpha of gene positions (25, 50, 75 or 100%) of the control values is replaced by the true perturbed values, and the mask is embedded and added to the token, so the model learns to complete a partly revealed perturbed profile. At 100% revealed it is pure reconstruction, and at inference all genes begin as control values. Predictions are refined in four cumulative steps in random gene order.

### 3.3 Prior-knowledge cross-attention

The six embeddings for the perturbed gene are projected into the model dimension and used as keys and values. The scGPT embedding is trainable ("soft"), the others are fixed. A decoder reconstructs the five external embeddings from the cross-attention projections, as a regulariser. Attention analysis on the Replogle-Nadig test set shows STRING and ESM-2 receive the most weight; randomizing each source separately hurts most for DepMap and STRING, particularly specificity and DEG accuracy.

### 3.4 Loss

Seven terms, equal weight: energy-distance MMD between predicted and true cell sets, concordance correlation coefficient (CCC) on pseudobulk fold changes, per-gene CCC across cells, a delta-norm penalty against shrinking effects toward zero, pseudobulk MSE, an InfoNCE contrastive loss on CLS embeddings, and prior reconstruction. These terms, together with tied embeddings and the delta-norm penalty, were chosen to counter "collapse" to a conservative mean prediction.

### 3.5 Scaling variant and test-time adaptation

X-Cell-Ultra drops scGPT weights and trains from scratch on interventional data only, in two curriculum phases: ten epochs on the top 5% highest-effect perturbations (3.8M cells, 4,996 conditions), then the full corpus at a lower learning rate, on 128 H200 GPUs with roughly 41% MFU. For unseen contexts, test-time adaptation fine-tunes the self-attention layers on unlabeled non-targeting control cell sets from the target domain with the MMD loss only (cross-attention frozen, about 200-1,024 sets), then predicts perturbations.

## 4. Results

Metrics are from the cell-eval package: Pearson delta, Overlap@N, DE direction match, DE log-fold-change Spearman, MAE, centroid accuracy.

| Task | Setting | Main result |
|---|---|---|
| Held-out perturbations, same contexts | 200 held-out genes in iPSC and HepG2 (full protein-coding context); vs C2S 2B (zero-shot), STATE (trained on a 5.5M-cell subset of Pisces), scGPT | Pearson delta 0.51 and 0.48, more than five-fold above the next best (STATE, 0.10) |
| External benchmark, genetic | Replogle-Nadig, 380 held-out HepG2 genes, fine-tuned; same split for all baselines | First on all six metrics; centroid accuracy 0.79 |
| External benchmark, ligands | Parse-1M, 59 held-out signalling perturbations in CD4 memory cells | Reported as strong; numbers are in a figure and not reproduced here |
| Zero-shot drugs | Tahoe-100M single-target inhibitors, drug encoded as its target gene, 50 cell lines | Pearson delta mean 0.31 vs 0.22 for STATE, MAE 0.08 vs 0.16; better for cell lines close to the training corpus |
| Zero-shot state change | Fine-tuned on resting Jurkat, predict CD3 complex and putative inactivators in stimulated Jurkat vs a linear transfer baseline | Larger and more accurate shift toward the resting state for CD3 genes (Mann-Whitney p < 0.01); better DEG auROC and Pearson delta; model also flags APPL2 and LRBA, later seen in an independent primary CD4+ T cell screen |
| Scaling | Five models, 83M-3.1B, 20 epochs on Replogle-Nadig | Train loss power law with exponent 0.32 (within the language-model range); test loss 5.62 to 5.00 but exponent only 0.03; DE Pearson r 0.291 to 0.315 at 1.6B, 0.312 at 3.1B |
| Unseen cell type | X-Cell-Ultra with TTA on held-out iPSC-derived melanocyte progenitors, 1,341 perturbations | Better than control mean, perturbation mean, STATE and X-Cell on Pearson delta, DE direction match and MAE (values in a figure) |
| Primary cells | 291 T-cell regulator perturbations, two donors, resting and 8 h / 48 h stimulated | Higher Pearson delta and DE direction match than X-Cell and STATE in all donor-condition pairs, most pronounced when stimulated |

Most notable findings: a large gain over STATE on held-out perturbations of seen contexts, a scaling analysis showing the data-starvation floor (the number of unique perturbation-context conditions, not parameters, is the limit), and zero-shot transfer to a state, a drug, and a primary cell setting.

Cautions: baselines were not all trained at the same scale (C2S zero-shot only, STATE on a subset); the headline five-fold figure is on the authors' own held-out split of their own data; the scaling study is on Replogle-Nadig with unique conditions held constant and shows saturation beyond about 1.6B on test metrics; several zero-shot results rely on test-time adaptation and are summarised in figures with no table of numbers in the main text; the Jurkat inactivation prediction is supported by literature and an independent screen but not by new experiments here.

## 5. Related work

- **[STATE](state.md)**: the main comparison. Both predict cell sets with an MMD-type loss, but STATE uses one-hot perturbations and an embedding model, whereas X-Cell adds prior-knowledge cross-attention, iterative diffusion refinement and much more interventional data. X-Cell reports large gains over STATE trained on a subset of the same data.
- **[scGPT](scgpt.md)**: initializes the 55M X-Cell and was fine-tuned as a baseline; X-Cell-Ultra drops it, trained on interventional data alone.
- **[GenePT](genept.md)**: provides one of the six prior embeddings, via text embeddings of gene summaries.
- **[C2S-Scale](c2s-scale.md)**: a language-model approach (cell sentences with a 2B model) used as a baseline; X-Cell argues for a continuous-value, set-level diffusion alternative.
- **[Tahoe-x1](tahoe-x1.md)**: another large-scale model built around a new data resource; here Tahoe-100M is used only as a zero-shot drug test set.

## 6. Limitations and open questions

- The scaling study shows test performance flattening beyond about 1.6B parameters at fixed data; the claim that perturbation prediction follows language-model-like scaling rests mainly on the training-loss exponent, while the test exponent is small. How much of X-Cell-Ultra's benefit over X-Cell comes from capacity versus the 2x data and curriculum is not cleanly separated.
- Perturbations are CRISPRi knockdowns of single protein-coding genes; the prior embeddings require protein-coding genes with ESM-2 entries. Combinations, overexpression and chemistry are only handled indirectly (drugs as their target gene).
- Zero-shot cell-type and primary-cell results need test-time adaptation on control cells from the target domain, so they are not strictly zero-shot with respect to the target expression distribution.
- Predictions are better for cell lines close to the training corpus (stated for the Tahoe test).
- Many comparisons are given in figures; baseline handling (zero-shot C2S, STATE on a subset) makes the size of the gain hard to calibrate.
- The dataset is the paper's main asset; whether others can obtain it for retraining is not stated in what I read. Model weights are said to be hosted on Hugging Face and software on GitHub.
- Open question: the mechanistic claim that cross-attention uses context-specific knowledge (higher attention to ESM-2, GenePT and DepMap during CD3E simulation in active Jurkat) is shown by attention weights and enrichment only, not by causal intervention on the priors beyond the randomization ablation.
