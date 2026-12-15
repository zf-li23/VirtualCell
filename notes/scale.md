---
node: SCALE
status: done
filled: 2026-12-14
---

# SCALE

> Predicts the treated cell population from a control population by encoding unordered cell sets into a set-aware latent space and training a conditional DiT to map the control endpoint to the treated endpoint directly, so no cell-to-cell pairing and no separate delta objective are needed.

| At a glance | |
|---|---|
| Architecture | Hierarchical set encoder (LLaMA-style or basic attention over genes within each cell, then a DeepSets layer across cells) with a set decoder; a conditional DiT transport network over latent cell tokens with condition tokens appended in every block |
| Input | A set of control cells (2,000 HVGs for the benchmarks) plus condition tokens: perturbation identity, cell type or line, batch, donor; for drugs a 2,048-d molecular fingerprint plus dose; for held-out genes a gene-target fingerprint plus developmental time |
| Objective | Stage 1: autoencoder with MSE + MMD (cell- and population-level). Stage 2: latent flow-matching-style transport, trained with direct endpoint prediction and endpoint loss (JiT-style x-pred / x-loss) toward the measured treated latent set |
| Parameters | 184M (SCALE-184M in the speed table; the main text gives no other count) |
| Training data | Trained on BioNeMo with sparse expression stored per condition |

## 1. Problem and motivation

Single-cell assays destroy cells, so an experiment gives one group of control cells and a different group of treated cells, never the same cells before and after. Many models nonetheless treat the task as cell-to-cell regression and create pairs at random or by a matching rule, so the model may learn the pairing rule instead of the population difference, and per-cell regression tends to drift to the mean response. Population-level objectives (distribution matching) fit the data better but often give weak perturbation-specific supervision, and the cited benchmarks (Systema and others) show models recovering the average control-to-treated difference while missing what is specific to each perturbation, or collapsing distinct perturbations to a shared mean.

The authors ask two separate questions: is exact cell correspondence needed to learn a useful endpoint map, and can an unpaired population model keep perturbation-specific information instead of compressing everything to the dataset mean.

## 2. Core idea

1. **Cells as unordered sets, transport between observed endpoints.** Control and treated cells are encoded as sets in a latent space, and a conditional transport model maps the control latent set to the treated latent set. The interpolation path used in training (related to flow matching) is explicitly only a computational device, not a model of biological time, since there are no intermediate time points or tracked cells.
2. **Predict the endpoint and supervise the endpoint.** Instead of predicting a velocity or a delta, the transport network directly predicts the treated latent population and is trained against the measured treated latent set. The authors argue this makes the supervision "delta-aligned" without an auxiliary delta loss, because the treated endpoint is conditioned on the control set, so the difference between them is what the model has to produce. In their ablation of JiT variants (predict endpoint or displacement, supervise either), endpoint prediction with endpoint loss was best among those completed, and all JiT variants clearly beat the plain flow formulation.

An optional prior-delta centering step at prediction shifts the predicted population mean toward the control mean plus a treatment effect estimated from the training split only, leaving cell-to-cell differences unchanged.

## 3. Method

### 3.1 Overview

```text
 control set X0 (N cells x G genes)  + conditions (perturbation, cell type, batch, dose, ...)
        |
   Stage 1: bi-level set encoder
     gene encoder per cell (shared, attention over genes)  -> h_i
     DeepSets: s = rho(mean phi(h_i)) -> fused back into each cell -> Z0
     set decoder reconstructs cells;  loss = MSE + MMD
        |
   Stage 2: latent transport
     Z_t = interpolation(Z0, Z1, t)   (training only; Z1 = encoded treated set)
     conditional DiT: cell tokens + condition token (attention over typed condition encoders)
        --> predicted treated latent Z1_hat   (endpoint loss vs Z1)
        |
   decode Z1_hat -> expression of treated set  (+ optional prior-delta centering)
```

### 3.2 Set-aware encoder

Each cell is encoded independently by a shared gene-level attention module, which is permutation equivariant across cells. A DeepSets layer then builds a permutation-invariant population summary that is fused back into every cell embedding. Shuffling cells therefore cannot change the represented population. The autoencoder is trained with MSE on individual expression values plus an MMD term between the original and reconstructed sets, so both single cells and the population distribution are retained.

### 3.3 Conditional transport and condition encoding

- Each condition type has an encoder suited to it: learned embeddings for categorical labels; for drugs, a molecular fingerprint with a sinusoidal dose encoding; for developmental held-out genes, a gene-target fingerprint (so an unseen gene can enter without a learned ID) plus stage embedding and a sinusoidal encoding of hours post fertilization.
- Condition tokens are combined by attention and appended to the cell tokens in every transport block. There is no positional encoding along the cell dimension, so conditioning does not introduce dependence on cell order.
- At inference the control set is encoded, the treated latent set is predicted in one deterministic pass, and the decoder returns expression.

### 3.4 Training system

Training data are stored as sparse matrices grouped by condition, with matched controls retrieved separately, and trained in the BioNeMo framework. The authors report epoch time down from 1298.43 s (STATE-280M, original framework) to 243.00 s (SCALE-184M), 12.51x more iterations per second, and 27,818 vs 21,584 cells/s (1.29x) as the fairer comparison, for the complete systems rather than the data loader.

## 4. Results

Benchmarks follow the CellEval protocol; Table 2 of the paper compares seven metrics, partly from published numbers, partly re-evaluated, so rows do not all share one pipeline.

| Task | Setting | Main result |
|---|---|---|
| CRISPR | Replogle-Nadig, 4 cell lines (K562, HepG2, Jurkat, RPE1), one line tested with some perturbations seen | Best on all seven metrics; e.g. PDCorr 0.7510 vs 0.4132 for STATE, DE overlap 0.4040 vs 0.2294 |
| CRISPR, specificity | Same data after removing cell-line and average-treatment effects | Median residual PCC 0.33 vs 0.05 (STATE); Direction@100 0.88 for SCALE (STATE value not reproduced here); only model whose median gene-specific score beat both the cell-line mean and perturbation mean baselines |
| CRISPR, shared vs line-specific | 738 targets in at least 3 lines | Shared-response PCC median 0.871 vs 0.082; context-modulation PCC 0.332 vs 0.049 |
| Cytokines | PBMC atlas (12 donors, 90 cytokines, 16 cell types); 30% of conditions of four evaluation donors seen in training | Best PDCorr 0.6430, DEOver 0.4430, DEPrec 0.5280; STATE has lowest MSE/MAE, scLAMBDA highest LFC Spearman, CPA highest direction agreement; mean delta Pearson 0.525, better than STATE in 85% of paired conditions |
| Cytokines, new cell type | Five cell types left out | Highest mean delta Pearson in all five, 0.657 (CD4 memory T) to 0.306 (plasmablasts) |
| Cytokines, new patient | Kang IFN-beta, one patient per split | Mean delta PCC 0.932 vs 0.924 for STATE, about 0.863 for CPA and BioLORD; better than STATE for six of eight patient means |
| Drugs | Tahoe-100M, five cell lines held out | Best on MSE 0.0003, MAE 0.0059, PDCorr 0.8584, DirAgr 0.8092; STATE better on DE overlap and precision; linear additive best on LFC Spearman |
| Drugs, sci-Plex | Held-out cell line, five held-out drug pairs, held-out 10 uM dose (training only 10 and 100 nM) | Highest delta Pearson for all five pairs (0.70-0.93, gain over direct addition 0.23-0.46); lower top-50 MAE than STATE in 94% of 561 dose-test comparisons; STATE had lower RMSE for four of five pairs |
| Development | ZSCAPE zebrafish, 28 genes, unseen-gene split | Lowest normalized E-distance; best combined delta Pearson, logFC cosine, DEG precision/recall on six test genes; 10.5 percentage points better direction accuracy over STATE across 724 stage transitions |
| Prospective test | SCALE-CytoTI scores from predictions (antitumour vs inflammation), IL-12, IL-15, IL-32b, IL-10 in PBMC from three donors, CD69 on CD8 T / NK and secreted IL-6, TNF-alpha, CXCL8, CCL2 | Four cytokines showed distinct activation and secretion patterns, and kept the same efficacy-inflammation quadrant across model splits and donors |

What to remember: SCALE does not win everywhere (the authors say so), but it is better at keeping responses specific to the target when cell-line or donor averages dominate, and the experimental follow-up used population-level predictions to choose cytokines with different profiles. Cautions: the cytokine experiment checks relative profiles and quadrant assignment rather than numerical accuracy, uses only four cytokines and three donors, and tests only the effector part of the antitumour score; the Replogle test shows some perturbations of the test line in training; the PBMC split completes partly measured donors rather than predicting new donors; much of the collapse argument rests on low-dimensional projections the paper itself calls descriptive; STATE baselines in places come from different training pipelines.

## 5. Related work

- **[STATE](state.md)**: the main baseline and conceptual neighbour (set-level population prediction with a distribution loss). SCALE contrasts with STATE by adding a set-aware latent autoencoder and direct endpoint transport, and reports less collapse of condition representations in the Replogle comparison.
- **[scVI](https://doi.org/10.1038/s41592-018-0229-2), [CPA](https://doi.org/10.15252/msb.202211517), [BioLORD](https://doi.org/10.1038/s41587-023-02079-x), [scLAMBDA](https://www.biorxiv.org/content/10.1101/2024.12.04.626878v1)**: latent-variable or disentanglement baselines for conditional response prediction; compared directly in the PBMC and Kang tasks.
- **[CellOT](https://doi.org/10.1038/s41592-023-01969-x) / [PerturbDiff](https://openreview.net/forum?id=yBAqonxCdp)**: cited as foundations for transport and distribution-level generative approaches to unpaired populations; SCALE keeps the unpaired population view but uses a conditional DiT in latent space.
- **[scGPT](scgpt.md)**: a gene-token foundation model used as a reference and baseline in the paper's setting; SCALE is trained on each benchmark rather than pre-trained at atlas scale.

## 6. Limitations and open questions

- No method is best on every dataset and metric; STATE remains stronger on some Tahoe differential-expression metrics, and the authors state that SCALE is not immune to collapse, which may still occur with weak condition labels, sparse response genes or out-of-support contexts.
- Endpoint-only training cannot reveal events between control and treatment; the transport path is not a trajectory. Time-course or lineage-tracing data would be needed.
- Developmental accuracy depends strongly on the number of treated cells and the measured stage; SCALE should not be read as a simulator of unmeasured development.
- Several analyses recover response direction and gene ranking better than exact effect size, and RMSE can favour STATE while delta Pearson favours SCALE, so the choice of metric changes the story.
- The PBMC atlas test does not cover completely new donors; the Kang task does not establish personalized clinical prediction. The experimental validation is ex vivo and does not measure toxicity in animals or patients.
- Not clear from the main text: the parameter count beyond the 184M speed-test model, whether the model is pre-trained across datasets or trained per benchmark, how much prior-delta centering contributes, and no code repository is stated in the paper text I read.
