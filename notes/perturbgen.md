---
node: PerturbGen
status: done
filled: 2026-12-14
---

# PerturbGen

> Predicts how a gene perturbation applied at an early cell state propagates to later states along a differentiation or time-course trajectory, using an encoder-decoder transformer over rank-ordered gene tokens that generates the target state conditioned on the source and intermediate states.

| At a glance | |
|---|---|
| Architecture | Encoder-decoder transformer: a pre-trained 12-layer encoder and a condition-aware decoder alternating self-attention and cross-attention, plus a small scVI-style count decoder (ZINB) |
| Input | Cells as rank-ordered gene tokens (Geneformer-style tokenizer), grouped into discrete states (time points or developmental stages); source state, intermediate context states, and a masked target state |
| Objective | Masked gene-token prediction (MaskGIT-style); pre-training on single cells without conditioning, then target-state prediction conditioned on context, plus a ZINB count reconstruction from the cell embedding |
| Scale | Encoder pre-trained on about 107 million single-cell transcriptomes from over 100 tissues; decoder trained per dataset; parameter count not stated in the main text |

## 1. Problem and motivation

Most in silico perturbation methods predict the response of a cell inside one observed state, usually in a fixed context such as a cell line, and often for perturbations never seen before. Models of dynamics (pseudotime, RNA velocity, neural ODEs, optimal transport, flow matching, diffusion) describe how cells move between states but are built for unperturbed systems. Nothing joins the two: a perturbation made early in a trajectory (a progenitor, a time point shortly after a stimulus) can change later states, and the effect depends on the state in which it is made.

Experimentally, testing perturbations across all states and time points is rarely feasible, and pooled CRISPR screens are hard to apply in vivo or to resolve over time. The authors want a model that, from observational multi-state data alone, simulates "knock out gene X at state 0, what does state S look like", at genome scale, and want it to be useful for biology: immune challenge, hematopoiesis, and organoid engineering.

## 2. Core idea

1. **Model transitions between observed states, not single snapshots.** Trajectories are treated as discrete, experimentally observed states (time points or stages). The model generates the expression of a target state conditioned on a source state and the intermediate states in between. This turns "perturbation response" into "downstream-state generation from a modified source".
2. **Perturb the source, read the downstream change.** Because the source is a ranked gene-token sequence, a knockout is simulated by removing or masking the gene token, and an overexpression by moving it to the top rank, as in Geneformer. Running the model with and without the edit and comparing the predicted target states gives a state-specific perturbation effect. No perturbation training data is used, so the model learns only from unperturbed observational data and relies on the learned gene-gene dependencies to propagate the edit.

Scaling the in silico knockout over thousands of genes gives a perturbation atlas. Genes with similar predicted downstream effects are clustered into perturbation-induced programs (PIPs), which can be annotated and linked to genetics.

## 3. Method

### 3.1 Overview

```text
 cells at source state s0 --tokenize (rank by normalized expression)--> X_s0
        |   (in silico KO: drop/mask gene token; OE: move to top rank)
        v
   pre-trained encoder (12 layers, frozen in stage-2) --> Z_s0
 intermediate states s_k --decoder forward-only (no gradient)--> Z_k
        |
   context C = concat(Z_s0, Z_k ...)  in stage order
        v
 target state s' (masked tokens) --> decoder (self-attn + cross-attn to C)
        |                                  |
        |                       MaskGIT-style iterative parallel decoding
        v
 predicted target tokens / cell embedding (mean of tokens)
        --> MLP + L2 norm --> ZINB count decoder --> predicted expression
 perturbed vs. control pass --> DEGs, cosine shift of embeddings
```

### 3.2 Tokenization and cell pairing

- Gene tokens follow the Geneformer tokenizer: expression is normalized by gene-specific non-zero medians from the pre-training corpus, expressed genes are ranked, and rank order sets token position.
- scRNA-seq cannot follow one cell across stages, so the encoder-decoder is trained on pseudo-pairs of cells sampled from successive stages. Pairing is restricted within covariate strata (cell type, tissue) when available, follows the differentiation tree for lineage-annotated data, and one source cell may pair with several downstream cells to handle branching. Dataset-specific pairing is listed in the supplement.
- Two positional encodings are added: a learnable one for gene rank within the cell and a sinusoidal one for the stage or time. The authors report this combination worked best empirically.

### 3.3 Training

- **Stage 1, pre-training.** Only the encoder is trained with masked gene-token prediction on about 107 million cells, without any state or time conditioning, to learn general gene-gene relationships.
- **Stage 2, decoder training.** The encoder is frozen and a randomly initialized decoder is trained. First, masked tokens of a randomly chosen target state are predicted from unmasked tokens in the same cell (self-attention) and from the context of the other states (cross-attention). Intermediate states are passed through the decoder without gradients to form the context, so the target loss cannot change the context representations. Second, the mean of gene-token representations serves as a cell embedding from which a ZINB count decoder reconstructs counts, adding a cell-level signal.
- Masking ratios are drawn from a scheduler and the same scheduler is used at inference, to reduce the training-inference mismatch.

### 3.4 Generation and perturbation inference

Generation is non-autoregressive: start from a fully masked target sequence and, over R iterations, predict all masked positions in parallel with bidirectional context, keep the most confident ones, and re-mask the rest according to a (cosine or power) schedule; each gene may appear once. A perturbation is evaluated with two forward passes and compared through cosine similarity of cell embeddings and through differential expression (log fold change) of the decoded counts.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Unseen time-point prediction | Three time-resolved scRNA-seq datasets (immune activation, embryonic development); vs neural ODE and flow-matching models | Best performance reported across datasets (details in supplementary figures; no numbers in the main text) |
| In silico IL1B knockout | In vivo human LPS challenge, PBMCs (new data, 119,360 cells; merged atlas 223,478 cells); KO at 90 min, predict 6 h and 10 h | Largest DEG counts in monocytes and DCs; interferon, NF-kB, AP-1 programs predicted down; compared against an independent IL-1 beta stimulation dataset, pathway reversal accuracy 75% (6 h) and 77% (10 h), empirical P = 0.003 / 0.004 against a permutation baseline |
| TF knockouts in HSPCs | Perturbation of 9 TFs (those of 19 with robust effects in a CRISPR dataset), in silico in MEMPs; vs CellOracle | Mean balanced accuracy of DEG direction 62.8-72.0% (CellOracle 43.5-52.7%); F1 macro 53.4-55.6% (CellOracle 22.9-28.9%); GATA1 KO: 76% of 108 Reactome sets with correct direction, empirical P = 0.022 |
| Hematopoiesis perturbation atlas | 3,108 genes passing QC, perturbed in LMPP/GMP/MEMP; Leiden clustering into PIPs | Age- and lineage-specific PIPs; early MK-erythroid PIP enriched for MK/platelet disorder genes (9 observed vs 1.3 expected, OR 8.9), lymphocyte activation PIP for immunodeficiency genes (11 vs 2.0, OR 7.1), using Open Targets evidence |
| Monogenic disease | In silico ETV6 KO in MK progenitors vs patient ETV6 thrombocytopenia cells (n = 2 patients) | 81% directional concordance of disease-relevant gene sets (empirical P = 0.00128); antigen presentation up (9/10 genes), platelet genes down (6/9) |
| Organoid design | Skin organoids, screen of 5,050 genes at day 6, rank by predicted FAP in stroma at day 29; GSK3B among top; validated with CHIR99021 (new scRNA-seq, 104,554 cells) | Predicted early-stage stromal DEGs agree with treated organoids (e.g. MMP2, MFAP4, HES1, DLK1); treated stroma has lower Sinkhorn divergence to human fetal skin stroma (mean Cohen's d about 1.16) |

Most memorable finding: a single model trained without perturbation labels yields predictions that are directionally consistent with independent perturbation or stimulation data at the pathway level, and one prediction (GSK3B/Wnt in organoid stroma) was followed by a wet-lab experiment.

Cautions: the validations are mostly pathway-level directional agreement against permutation baselines, and gene-level agreement is shown for selected genes; the IL1B check compares a knockout with the opposite stimulation in a different dataset; the CRISPR benchmark uses only 9 TFs and a single comparator (CellOracle); the monogenic comparison uses two patients; the main text gives no number for the time-point prediction benchmark. Comparison with perturbation-trained models (e.g. [STATE](state.md)) is absent because they answer a different question.

## 5. Related work

- **[Geneformer](geneformer.md)**: provides the rank-value tokenization and the knockout/overexpression-by-token-edit recipe. PerturbGen differs by applying the edit at a source state and propagating it to downstream states through an encoder-decoder, rather than reading the shift within one state.
- **[CellOracle](https://doi.org/10.1038/s41586-022-05688-9)**: GRN-based perturbation prediction from ATAC-derived networks, operating within individual states. The direct benchmark for the TF knockouts; PerturbGen is reported as better on DEG direction.
- **[PRESCIENT](https://doi.org/10.1038/s41467-021-23518-w) / [MIOFlow](https://arxiv.org/abs/2206.14928) / [OT-CFM](https://arxiv.org/abs/2302.00482)** (neural ODE, optimal transport and flow-matching trajectory models): generate unseen time points but are built for unperturbed systems; they are the baselines for time-point prediction.
- **[STATE](state.md), [GEARS](https://www.nature.com/articles/s41587-023-01905-6)** and similar predictors: learn from perturbation screens to predict responses in a single context; PerturbGen needs no perturbation labels but then cannot be trained or calibrated on measured perturbation outcomes.

## 6. Limitations and open questions

- The authors note that sparsely sampled stages, poorly resolved transitions, or heterogeneity inside a state label make state-to-state mappings less reliable and long-range forecasting harder.
- Only transcript levels are modelled (rank tokens); post-transcriptional regulation, protein activity, chromatin and cell-cell communication are absent, which matters when signaling or microenvironment drives fate. Performance may favour well-represented tissues.
- Cells are pseudo-paired across stages, so the learned "transition" is a statistical association between populations; whether it captures causal propagation, rather than correlated state differences, is not tested directly beyond the validation cases.
- Knockout is a token deletion in a rank-ordered input; how well this approximates real loss of function (and how a masked low-ranked gene could have any effect) is not examined in the main text.
- Evaluation depends on external datasets matched by cell-type alignment and pathway-level concordance; absolute effect sizes and calibration are not assessed. Supplementary material (ablations, hyperparameters, parameter count) was not available in the text I read.
