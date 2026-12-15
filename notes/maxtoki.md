---
node: MaxToki
status: done
filled: 2026-12-14
---

# MaxToki

> A Geneformer-lineage transformer decoder that first learns to generate single-cell transcriptomes as ranked gene lists, then is taught through in-context prompts of cells along an aging trajectory to predict how much time separates two cell states, or to generate the cell state a given time away.

| At a glance | |
|---|---|
| Architecture | Dense transformer decoder with RoPE position embeddings; 217M parameters (11 layers, 1232 dim, 8 heads) and 1B parameters (20 layers, 2304 dim, 16 heads) |
| Input | Rank value encoding of each cell (protein-coding genes ranked by normalised expression, vocabulary of 20,271 genes); in stage 2 a prompt of 2–3 context cells with timelapses between them, plus a query |
| Objective | Stage 1: autoregressive next-ranked-gene prediction. Stage 2: generate the query cell (cross-entropy) or regress the query timelapse as a continuous number (MSE) |
| Parameters | 217M, 1B |
| Training data | Genecorpus-175M (~175M human cells) for stage 1; ~100M simulated aging trajectories from a ~22M-cell population aging corpus for stage 2; nearly 1 trillion gene tokens in total |

## 1. Problem and motivation

Single-cell foundation models, including Geneformer from the same lab, model one cell at a time: they learn a static snapshot of a cell state. Many questions in biology are about how cell states change over time, aging being the motivating one: which cells drift toward an older state, how fast, and which genes could push them back. Human aging cannot be followed longitudinally in single cells, so the authors want a model that can reason over time from population data, predict how old a cell state looks relative to others, generate plausible states at unseen time points, and be queried in silico for genes that accelerate or reverse aging.

## 2. Core idea

Treat a temporal trajectory as a prompt. After a generative pretraining stage that teaches the model what a transcriptome looks like, the context is extended so that several cells, separated by special tokens and annotated with timelapses, fit in one sequence. The model then has to infer, from the trajectory in the prompt alone (cell type, donor and sex are never given explicitly), either the time gap to a query cell or the cell state at a query time. This is in-context learning over trajectories rather than training one regressor per tissue.

## 3. Method

### 3.1 Overview

```
Stage 1: generative pretraining (context 4,096 genes)
  cell -> rank value encoding [g1 g2 ... gN]
       -> decoder predicts g_{k+1} from g_1..g_k   (Genecorpus-175M)

Stage 2: temporal training (context extended to 16,384 with RoPE scaling)
  prompt = <cell A> dt_AB <cell B> dt_BC <cell C>  + query
     query type 1: <query cell>   -> predict timelapse   (continuous number, MSE)
     query type 2: <query dt>     -> generate cell state (ranked genes, cross-entropy)
  trajectories: ~100M simulated from population aging data
                (stratified by cell type and sex, ordered by donor age; dt can be negative)
```

### 3.2 Stage 1: generative transcriptome pretraining

Each cell is encoded as Geneformer-style rank values: genes ordered by expression normalised against their expression across the corpus, so that housekeeping genes are pushed down and cell-state-defining genes up. The decoder is trained to emit the next gene in this ranking given the preceding ones. A context of 4,096 genes covers all in-vocabulary genes for 93% of cells. Genecorpus-175M contains ~175M human single-cell transcriptomes, with no tissue above 25% of the corpus, deduplicated by publication, and with malignant cells and immortalised lines excluded. A sweep of partially trained models showed that the autoregressive loss improves as a power law in parameter count; two sizes were then fully trained, 217M in full precision and 1B in mixed precision.

### 3.3 Stage 2: temporal prompting

The context is extended to 16,384 tokens by RoPE scaling so that several cells fit in one sequence. Training trajectories are simulated from a population aging corpus of ~22M cells from ~3,800 sex-balanced, disease-free donors spanning birth to 90+, covering ~600 cell types: cells are stratified by cell type and sex and ordered by donor age to form pseudo-trajectories. A prompt holds 2–3 context cells and the timelapses between them, then either a query cell (the model outputs the timelapse to it) or a query timelapse (the model generates the cell). Timelapses can be negative, so the model must also infer past or intervening states. Timelapses are represented with continuous numerical tokenization and trained with MSE, which worked better than treating them as categorical tokens with cross-entropy. For the partial-reprogramming application the same format is used with pseudotime in place of age.

### 3.4 Engineering

Training used NVIDIA BioNeMo, NeMo, Megatron-LM and Transformer Engine. Using bf16, FlashAttention-2 and feed-forward dimensions made compatible with the attention-head layout gave about 5x throughput and a 4x larger batch per H100 80GB GPU. KV caching for generation (Megatron-Core dynamic inference) made generation more than 400x faster.

## 4. Results

| Task | Setting | Result |
|---|---|---|
| Timelapse prediction | held-out ages / held-out cell types | Pearson correlation 0.77 / 0.85; significantly better than the same baseline and SGDRegressor |
| Timelapse prediction | median error within seen trajectories (supplementary figure) | MaxToki 87 vs 180 for a baseline that guesses the most common age of that cell type and sex, and 178 for a linear SGDRegressor; units not stated in the main text |
| Cell generation at a prompted time | nearest ground-truth neighbour | matches the prompted age; 82% cell type agreement with an external classifier |
| Generated cells as training data | classifier trained on generated vs real cells | nearly matches real-cell performance; a "bag of genes" control with shuffled ranks fails |
| Partial reprogramming (OSKM) | pseudotime trajectories in cytotoxic T cells, dermal fibroblasts, aortic endothelial cells | predicts held-out inflection intervals and non-monotonic gene activation |
| Disease age acceleration (never trained on disease) | lung mucous secretory cells in heavy smokers; lung fibroblasts in pulmonary fibrosis; microglia in Alzheimer's disease | ~5, ~15 and ~3 years older respectively; the microglia result replicates in a second cohort only in homeostatic microglia; no acceleration in mild cognitive impairment or Alzheimer-resilient donors |

Other findings:

- **Generated cells are real-looking singlets.** A doublet detector classifies them as singlets, so the model is not just averaging neighbouring states.
- **What the model uses.** Shuffling gene rank order hurts held-out cell-type prediction, and masking either the context or the query hurts about equally, so the prediction depends on both the trajectory and the query. About half of the attention heads attend more to transcription factors than expected, and heads specialise by prompt component in a cell-type-specific way across ~60 cell types (analysis done with the 217M model).
- **In silico perturbation in the heart.** Perturbations are applied to the query cell, and a gene's effect is judged by whether the model then infers a shorter or longer timelapse. In cardiac fibroblasts the predicted effect of repression correlates inversely with each gene's expression slope across aging. GSN repression was predicted to rejuvenate; ZBTB16 repression was predicted pro-aging in capillary endothelial cells and, experimentally, reduced cell numbers and increased senescence (beta-gal). Five new predicted pro-aging cardiomyocyte targets plus the positive control ATF3 were overexpressed by AAV in iPSC-derived cardiomyocytes: states shifted toward the ATF3 state, mTOR, AGE-RAGE, inflammatory, mitochondrial and SASP programs were enriched, calcium transients slowed and beating became more irregular. P4HA1 and RASGEF1B also induced senescence in primary cardiac fibroblasts and, delivered by AAV9 to adult mice, reduced ejection fraction and global longitudinal strain after 6 weeks.

## 5. Related work

- [Geneformer](geneformer.md): same lab and same rank value encoding and in silico perturbation idea, but an encoder that models single static cells; MaxToki switches to a generative decoder and adds time through multi-cell prompts.
- [scGPT](scgpt.md): also generative over gene tokens, but generates expression values for genes inside one cell using masked attention; it has no notion of time between cells.
- [scPRINT-2](scprint-2.md): generates counterfactual cell states by changing conditioning tokens (e.g. organism or disease labels); MaxToki instead conditions generation on a trajectory of example cells and a numeric timelapse.

## 6. Limitations and open questions

- The aging trajectories are pseudo-longitudinal: cells from different donors of different ages, ordered by age. They are not time series from one individual, and donor-level variation is mixed with age.
- The median timelapse errors (87, 180, 178) are given without units in the main text, so how large they are in years or months cannot be read off from the text.
- The paper trains both 217M and 1B models but the main text does not clearly compare them on the downstream temporal tasks, and interpretability is done only on the 217M model.
- In silico perturbation was validated experimentally only in cardiac cell types; whether targets generalise to other tissues is open.
- Disease acceleration estimates rely on the model's age predictions for disease cells, which it never saw in training; the microglia replication was partial, which shows how much cohort and subtype matter.
- The main text does not detail how many genes per cell fit into the extended context when 3–4 cells share 16,384 tokens, or whether cells are truncated.
