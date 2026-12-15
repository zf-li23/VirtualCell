---
node: STATE
status: done
filled: 2026-12-14
---

# STATE

> Predicts how a perturbation changes a whole population of cells in a new cellular context by letting a transformer attend over sets of covariate-matched control cells and training it with a distribution-level (MMD) loss, optionally in the space of a pretrained cell embedding.

| At a glance | |
|---|---|
| Architecture | Two modules: State Transition (ST), a bidirectional transformer over sets of cells (LLaMA or GPT-2 backbone); State Embedding (SE), a transformer encoder with an MLP decoder |
| Input | ST: a set of control cells (top-2,000 HVG expression or SE embeddings) + a perturbation label (one-hot) + optional batch; SE: the top 2,048 expressed genes of a cell, each as an ESM-2 protein embedding plus an expression embedding |
| Objective | ST: MMD (energy-distance kernel) between predicted and observed perturbed cell sets; SE: expression reconstruction along two axes (across genes within a cell and across cells for a gene) |
| Parameters | SE: about 600M (a 100M variant is also released); ST: not reported |
| Training data | SE: 167M observational/interventional human cells (CZ CELLxGENE, scBaseCount, Tahoe-100M); ST: over 100M perturbed cells |

## 1. Problem and motivation

Perturbation datasets have grown rapidly, but deep models have not consistently beaten linear or mean baselines when transferring perturbation effects to new cellular contexts. The authors attribute this to two sources of noise that mask the true effect:

- **Within-population heterogeneity.** scRNA-seq destroys the cell, so the pre-perturbation state of a perturbed cell is never observed. Many methods pair each perturbed cell with a random control cell sharing its covariates (GEARS-style), which implicitly assumes the control population is homogeneous. This breaks when cell cycle, lineage bias or a mixture of cell types varies more than the perturbation signal. Generative or optimal-transport models address distributions explicitly, but in practice they have not outperformed simpler methods, and OT methods scale poorly.
- **Across-dataset technical variation** (sequencing depth, chemistry, transduction efficiency). Existing single-cell foundation model embeddings are tuned to separate cell types and are poor at separating subtle genetic perturbation effects.

The goal is a model that generalizes the effect of *known* perturbations to underrepresented or unseen cell contexts (cell lines, cell types, donors), plus a benchmark (Cell-Eval) that measures what a biologist actually reads from a screen.

## 2. Core idea

1. **Predict sets of cells, not single cells.** ST takes a set of covariate-matched control cells (e.g., 768 cells for Tahoe-100M) and a perturbation, and outputs a set of perturbed cells, one per input cell. Self-attention across cells lets the model see the heterogeneity of the basal population, and an MMD loss compares predicted and observed populations as distributions, so no cell-to-cell pairing is needed. Ablations show that set size matters (validation loss improves up to 768 cells) and that the full model beats both a set-size-1 version and a pseudobulk (mean-pooling) version; removing self-attention clearly hurts.
2. **Use a perturbation-aware cell embedding to cross datasets.** SE is a single-cell foundation model whose loss reconstructs expression both within each cell and for each gene across cells in the minibatch, which pushes the embedding to capture relative variation between cells rather than only cell identity. When ST operates in SE space, it can transfer effects into contexts where no perturbation was observed during training.

The paper also frames this formally: the perturbed population is modelled as basal heterogeneity plus a population-level perturbation effect plus noise; ST models the first two and SE is meant to absorb technical noise. A theoretical section argues that the continuous OT map between control and perturbed populations lies within ST's solution space, so ST can recover an OT solution without being restricted to one.

## 3. Method

### 3.1 Overview

```text
 control cells (covariate-matched set of S cells)
        |  expression (2k HVG)  or  SE embedding
        v
  cell encoder  +  perturbation encoder (one-hot)  [+ batch encoder]
        |              (added to every cell token)
        v
  ST transformer: bidirectional self-attention across the S cells
        |
        v
  predicted perturbed cell set  --MMD (energy kernel)-->  observed perturbed set
        |
        (SE mode) MLP decoder -> log expression  (auxiliary loss, weight 0.1)

 SE pretraining (separate):
  top-2048 genes/cell -> ESM-2 gene emb + expression emb + [CLS] + dataset token
        -> 16-layer transformer -> [CLS] cell embedding
        -> MLP(cell emb, gene emb) -> expression of sampled expressed/unexpressed genes
```

### 3.2 State Transition (ST)

- Cells are grouped by known covariates (perturbation, cell context, batch); each perturbed group is chunked into fixed-size sets and paired with an equally sized control set with matching covariates.
- Each cell is mapped to a hidden vector; the perturbation embedding is added to every cell token. All analyses in the paper use one-hot perturbation encodings, so ST can only predict perturbations it has seen.
- The backbone is a HuggingFace LLaMA or GPT-2 modified to use bidirectional attention. GPT-2 is used for sparse datasets such as Replogle-Nadig, with the argument that LayerNorm behaves better in low-data regimes.
- Loss: batch-averaged MMD between the predicted and observed perturbed sets, with the energy-distance kernel. In SE mode, ST predicts embeddings and a decoder maps them back to the HVG expression space, with the expression term down-weighted by 0.1.
- Combinatorial perturbations are simulated by running two forward passes in sequence. Unseen genetic perturbations are approximated as linear combinations of learned drug-perturbation embeddings and fed in without retraining.

### 3.3 State Embedding (SE)

- Input: for each cell, the top L = 2,048 genes by expression. Each gene is represented by an ESM-2 (15B) protein embedding averaged over its transcripts, combined with a learned expression-count embedding. A [CLS] token and a learnable dataset token are prepended; the dataset token is meant to soak up dataset-specific technical effects.
- Encoder: 16 transformer layers, 16 heads, hidden size 2,048, about 600M parameters. The cell embedding is the [CLS] output.
- Decoder: a small MLP predicting the expression of a target gene from the cell embedding and that gene's embedding. The asymmetry (large encoder, small decoder) forces the cell vector to carry the information.
- Training targets per cell: 512 highly expressed genes and 512 unexpressed genes. The loss combines a per-cell term across genes and a per-gene term across cells in the minibatch.

### 3.4 Cell-Eval

An evaluation suite organized around Perturb-seq readouts: (1) expression counts, with a normalized perturbation discrimination rank and Pearson correlation of expression deltas; (2) differential expression, with AUPRC of DEG calls from Wilcoxon p values (FDR 0.05), Spearman correlation of log fold changes on true DEGs, and DEG overlap / precision at k; (3) effect size, with the Spearman correlation of the number of DEGs per perturbation. Context mean and perturbation mean baselines are included so that memorizing training-set effects is visible. Cell-Eval was used to score the Virtual Cell Challenge.

## 4. Results

Context generalization with 30% of the test context's perturbations seen in training (ST+HVG). Baselines: context mean, perturbation mean, linear model, GEARS, CPA, scVI, scGPT.

| Task | Setting | Main result |
|---|---|---|
| Perturbation discrimination (normalized rank) | Tahoe-100M (5 held-out cell lines) / Parse-PBMC (cytokines, leave-one-cell-type-out) / Replogle-Nadig (CRISPRi, leave-one-cell-line-out) | Absolute improvement of 66% / 29% / 10% |
| Pearson of expression deltas | same | Beats the second-best method by 91% / 48% / 10%; the runner-up here is the context mean |
| DEG overlap (k = number of true DEGs) | same | Absolute improvement of 75% / 35% / 36% |
| Log fold change Spearman on true DEGs | same | Best on Tahoe-100M (+9% absolute); second-best on Parse-PBMC and Replogle-Nadig (scVI is strong here) |
| Effect size ranking (Spearman of #DEGs) | same | 118% / 35% / 25% higher; absolute correlation of 0.9 on Tahoe-100M |
| Embedding quality (linear probe for perturbation label) | two held-out Perturb-seq datasets | SE separates perturbations better than scFoundation, scGPT, UCE, TranscriptFormer and even raw expression |
| Fully unseen context | Tahoe-100M, Parse-PBMC | ST+SE beats ST+HVG on all metrics except fold change |
| Pretrain on Tahoe-100M, fine-tune on query datasets | 5 datasets, 34 contexts, 2,102 perturbations | ST+SE ranks effect sizes better than the perturbation mean and ST+HVG (Parse-PBMC: more than 19% improvement, Spearman near 0.7); gains do not consistently extend to other metrics |
| Downstream uses | Tahoe-100M held-out lines | Viability regression on predicted profiles: Pearson 0.52 vs 0.31 (perturbation mean) and 0.2 (context mean); drug similarity map ARI above 0.7 vs below 0.1; cell-cycle score error improved by 36.7% (G2/M) and 45.6% (S) |

The most useful takeaways: gains grow with dataset size and heterogeneity (large on Tahoe-100M and Parse-PBMC, modest on the genetic screen), and effect-size ranking transfers much better than gene-level DEG identity. The genetic-perturbation results are weaker and correlate strongly with true effect size; no single baseline was consistently second there. The in silico drug-combination and genetic-perturbation simulations (synergy vs DrugComb, viability vs DepMap) are illustrative rather than systematic benchmarks.

## 5. Related work

- **[GEARS](https://www.nature.com/articles/s41587-023-01905-6)** / random control pairing: the main foil. GEARS maps each perturbed cell to a random covariate-matched control and adds a gene-graph prior for unseen genetic perturbations. STATE drops the pairing assumption by modelling sets, but gives up generalization to unseen perturbations because it uses one-hot labels.
- **[CPA](https://doi.org/10.15252/msb.202211517), [scVI](https://doi.org/10.1038/s41592-018-0229-2), [CellOT](https://doi.org/10.1038/s41592-023-01969-x)** and other OT-based methods: distribution-aware alternatives (disentangling autoencoders, optimal transport). STATE models distributions with attention plus MMD instead of explicit latent factorization or OT maps.
- **[scGPT](scgpt.md), [scFoundation](scfoundation.md), [UCE](uce.md), [TranscriptFormer](transcriptformer.md)**: cell foundation models whose embeddings SE is compared against for perturbation separability; SE differs mainly in its two-axis loss and dataset token.
- **[Tahoe-x1](tahoe-x1.md)**: a scGPT-style foundation model pretrained on overlapping data (Tahoe-100M, scBaseCount, CELLxGENE). It reuses STATE's ST module and splits, swapping SE-600M for its own cell embeddings, and reports better transfer, which suggests ST is a reusable component and SE is the part most open to replacement.

## 6. Limitations and open questions

- Predicts only the top 2,000 HVGs, not the full transcriptome.
- Perturbations are one-hot, so unseen perturbations are out of scope (the linear-combination trick for genetic perturbations is a workaround, not a benchmarked capability).
- Zero-shot transfer to an entirely new dataset is limited; the target context should resemble the training contexts. Most evaluations hold out contexts within one dataset.
- Gene-level metrics (which DEGs, fold changes) are much less impressive than effect-size ranking, especially for subtle genetic perturbations.
- Hyperparameters such as set size and backbone differ by dataset, which makes it unclear how much tuning is needed for a new dataset.
- Open question: how much of SE's advantage comes from the two-axis loss versus the dataset token or simply the training data that includes Tahoe-100M, which also supplies the main evaluation data. The paper does not provide a clean ablation of this in the main text.
