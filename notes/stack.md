---
node: STACK
status: done
filled: 2026-12-14
---

# STACK

> A cell-set foundation model with tabular attention, alternating attention within each cell over learned "gene-module tokens" and across the cells of a sample. Each cell's embedding is refined by its context, and after a self-distillation post-training step the model can do in-context learning: given prompt cells (for example perturbed T cells) and query cells (for example control B cells), it generates the query cells under the prompt's condition.

| At a glance | |
|---|---|
| Architecture | 1-layer projection into n = 100 learned gene-module tokens per cell → 6 or 9 tabular blocks (intra-cell MHA over tokens, inter-cell MHA over the set, token-wise FFN) → cell-wise MLP decoder to negative binomial parameters |
| Input | A set of K = 256 cells from one experiment (sample), over a union-of-HVG gene list (at most 15,012 genes); no gene-ID tokens, no [CLS] |
| Objective | Pretraining: NB reconstruction of genes masked across all cells of the set (rectangular mask, ratio drawn from 0.1–0.8) + sliced-Wasserstein regulariser pulling embeddings to a set-centred standard Gaussian. Post-training: self-distillation with an EMA teacher to reconstruct held-out target cells from type-matched query cells given prompt cells |
| Parameters | 69M to 629M across configurations; the count of the Large model used for main results is not stated |
| Training data | Pretrained on 149M human cells from 19,978 scBaseCount samples; post-trained on about 55M CELLxGENE cells plus Parse 10M PBMC (12 donors × 90 cytokines) |

## 1. Problem and motivation

Single-cell foundation models embed each cell independently and act as gene-level "denoisers". They often fail to beat PCA or scVI zero-shot, and they barely beat simple baselines for perturbation prediction even after fine-tuning. The authors point to three causes:

1. Single-cell counts are noisy, so information should be pooled across related cells, an idea used in [STATE](state.md) for perturbations but not in foundation-model pretraining.
2. Cell-level objectives cannot see population-level shifts or cell–cell dependencies.
3. Downstream use relies on task-specific fine-tuning instead of the in-context learning large transformers are capable of.

Supervised perturbation models such as STATE need a great deal of labelled data for each condition and cannot easily predict effects in cell types or donors for which only observational data exist.

## 2. Core idea

- **Context-aware cell embeddings.** Inputs are sets of cells from the same sample. Inter-cellular attention lets each cell borrow signal from its neighbours in the set, which improves embeddings of subtle states such as disease, perturbation or donor phenotype at inference time, with no fine-tuning.
- **Learned gene-module tokens.** Instead of one token per gene, a linear projection turns the expression vector into 100 tokens. The model must learn its own gene groupings: 75.3% of the top-10 genes per token are unique to one token, and the groups are GO-coherent. This is far cheaper than gene-level tokens and uses no external gene semantics.
- **Rectangular masking plus latent regularisation.** The same genes are masked in every cell of the set, so they cannot simply be copied from neighbours, which forces cell-specific reconstruction. A sliced-Wasserstein term makes embeddings decompose into a set constant plus Gaussian noise, which supports linear identifiability and prevents memorisation.
- **In-context learning via post-training.** Analogous to masked diffusion over cells: within a sample, some cell types are kept as *prompt* and others become *targets*, and the targets are replaced by type-matched *query* cells from another sample. The model learns to turn queries into the targets' counterfactual state. At inference an MLP confidence classifier guides iterative unmasking (T = 5 steps).

## 3. Method

### 3.1 Overview

```text
cell set X ∈ R^{K×G} (K=256 cells from one sample; genes masked column-wise for ALL cells)
        │  1-layer perceptron + module embedding
        ▼
  Z ∈ R^{K × 100 × d}
        │  × N_L tabular blocks:
        │     intra-cell MHA (over 100 tokens, per cell)
        │     inter-cell MHA (over K cells, token dims flattened to 100·d)
        │     token-wise FFN
        ▼
  cell embedding Ē ∈ R^{100·d} (concatenated tokens) ──► MLP ──► NB(ρ, θ) per gene
  losses: NB NLL on masked genes + λ·SlicedWasserstein(Ē, N(set mean, I))

post-training / ICL:
  [prompt cells (condition)] + [query cells (cell type of interest)] ──► Stack ──► query under condition
  student vs EMA teacher; MLP confidence classifier ─► iterative unmasking at inference
```

### 3.2 Pretraining details

Token size d is 8, 16 or 32, giving a per-cell embedding of 800 to 3,200 dimensions. Cells with 300–7,000 detected genes and at least 700 UMIs are kept. Base and Large models were trained for 10 epochs with AdamW, and pretraining takes 2–3 days on one H100 thanks to a custom chunked h5py dataloader (about 16k cells/s). In the scaling study, a wider hidden dimension helps, validation loss is best at a set size of 256, and inter-cell attention starts to beat the no-inter-cell ablation once a set contains more than 32 unique cells.

### 3.3 Post-training

Sets of 512 cells are split into 128 prompt cells and 384 query/target cells. Losses match target distributions in both embedding and expression space, using a zero-inflated normal approximation in expression space so it can be reparameterised. A causal mask is added in post-training, and the model is trained for 8 epochs starting from Stack-Large.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Disease / phenotype probing | Kidney, lymph node, brain and lung atlases (38–223 donors), per-cell-type linear and MLP probes, donor-held-out; against PCA-HVG, scGPT, UCE, State-SE, TranscriptFormer, scVI fine-tuned and scVI from scratch | Stack best except one LUCA category, where it trails State-SE by 2.2% (LUCA was partly in both models' training data); other foundation models show no consistent advantage over PCA or scVI from scratch |
| Perturbation classification | OpenProblems, Tahoe-100M, Parse, Xaira | Best on all four and the only model consistently above scVI from scratch; about 100% better than the best alternative on Tahoe and Parse |
| Integration | scIB on Tabula Sapiens | Best in 21 of 25 tissues; +1.8% over State-SE averaged over the observational datasets |
| Context ablation | Shuffled or same-cell-type-only cell sets | Shuffling context drops Stack to roughly baseline level, so the gain comes from context |
| In-context prediction | 31 evaluations across 4 ICL settings on 7 unseen datasets (cytokine across cell types, cross-dataset donors, held-out cell type per donor, cross-dataset generation) | Ranked first in 28 of 31; DonorMean (oracle) wins pseudobulk metrics for held-out cell types; cross-protocol cytokine transfer (TNF-α, IL-6) is near zero for all methods |
| Perturb Sapiens | 90 Parse cytokines + 111 OpenProblems drugs as prompts, Tabula Sapiens as query | A virtual atlas over 28 tissues; epithelial type I IFN, IL-13 and IL-1β responses agree with in vitro data better than the prompt immune cells do; TNF-α and IL-17 responses do not match epithelial ground truth |

The key insight is that making context part of the input changes what zero-shot means. Stack is reported as the first single-cell foundation model to consistently beat scVI trained from scratch on the target data, and the shuffling ablation ties that gain to context. The ICL results are impressive in breadth, but the paper itself shows that a "closest same cell type in the prompt" baseline is strong, and that pseudobulk correlations are often no better than baselines. Most perturbation evidence is immune-centric. Perturb Sapiens is validated only on a handful of epithelial cytokine cases.

## 5. Related work

- **[STATE](state.md)**: from the same institute, and the inspiration for pooling across cell sets. STATE is trained supervised on perturbation transitions and needs large labelled data. Stack is self-supervised and gets perturbation prediction from prompting, and it outperforms STATE in the low-data cross-experiment tasks tested.
- **[Tabula](tabula.md)**: also frames single-cell data as a table, but attends only over genes within a cell. Stack's tabular blocks attend both within cells and across cells, after TabPFN and TabICL.
- **[PULSAR](pulsar.md)**: also uses cells as tokens over a sample, but compresses the set into a donor embedding on top of frozen UCE. Stack learns end-to-end from counts and keeps per-cell outputs.
- **[UCE](uce.md)** / **[TranscriptFormer](transcriptformer.md)**: independent-cell embedding baselines that Stack beats on probing. Unlike them, Stack has no cross-species gene representation.
- **[scVI](https://doi.org/10.1038/s41592-018-0229-2)**: Stack's decoder borrows scVI's negative-binomial generative process, but the latent is high-dimensional and context-dependent.

## 6. Limitations and open questions

- Human only. The learned linear tokenisation over a fixed gene list does not carry across species.
- An embedding now depends on which other cells are in the set. Reproducibility and comparability across differently composed sets (small samples, sorted populations) need care, and the paper's same-cell-type experiment only partly addresses this.
- Calibration for rare cell types and weak perturbations is unresolved. The confidence classifier flags rare types as low confidence.
- Post-training data are mostly in vivo immune cells, so generalisation to in vitro and non-immune perturbations is uncertain. Secondary-signalling effects (TNF-α) lead to mismatches.
- The exact parameter count of the "Large" model used for all main results is in a table that did not survive text extraction, so it is not stated here.
