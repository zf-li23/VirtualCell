---
node: Lingshu-Cell
status: done
filled: 2026-12-14
---

# Lingshu-Cell

> A masked discrete diffusion model over quantised expression tokens for all about 18,000 genes, with no gene selection or ordering. It generates realistic cell populations unconditionally and, given prepended cell-context and perturbation tokens, predicts whole-transcriptome responses to genetic and cytokine perturbations.

| At a glance | |
|---|---|
| Architecture | Bidirectional transformer (13 blocks, D = 640, 10 heads, RoPE, SwiGLU, RMSNorm) acting as a mask predictor; random-permutation linear compression of gene tokens into groups of 8 or 32 before the transformer, expanded back afterwards |
| Input | One token per gene over a fixed 18,080-gene list: raw UMI count quantised into 280 levels (exact up to 99, then about two significant digits per decade up to 9,999) plus an overflow token; optional condition tokens (cell line or donor, perturbation) |
| Objective | Masked discrete diffusion: mask each token with probability t ~ U(0,1) and predict the original tokens by cross-entropy on the masked positions (a variational bound on the NLL) |
| Parameters | not reported |
| Training data | Trained per setting, not as one pretrained model: e.g. 630k PBMC control cells; 2.6M CELLxGENE cells across 8 human tissues; 248k cells from 4 other species; about 0.5M cells for the H1 genetic perturbation task |

## 1. Problem and motivation

Transcriptome foundation models (scGPT, Geneformer, scFoundation, CellFM) learn static representations, not a distribution one can sample from. Existing generative models (scVI, scDiffusion) assume continuous latents or continuous noise, which fits sparse, discrete, unordered counts poorly. Autoregressive models force an arbitrary gene order. Perturbation models such as STATE, CellFlow or scDFM learn a direct control → perturbed mapping without modelling the underlying state distribution. The authors want a "cellular world model": a model of the distribution of transcriptomic states that also supports conditional simulation under interventions.

## 2. Core idea

- **Discrete diffusion matches the data.** Masked discrete diffusion (as in LLaDA-style text diffusion) corrupts by masking, not by adding Gaussian noise, and reconstructs in any order. That suits permutation-invariant, zero-inflated counts. A cell becomes a fixed-length sequence of quantised count tokens, one per gene, covering the full gene list instead of HVGs or a top-k ranking.
- **Log-like quantisation.** Counts below 100 are kept exactly. Larger counts keep about two significant digits per decade, giving a vocabulary of 281, which preserves resolution where most data lie.
- **Sequence compression.** 18,080 tokens are too long for full attention, so embeddings are randomly permuted, grouped (S = 8, or 32 for perturbation) and linearly projected into one vector per group. The transformer runs on the short sequence and a linear map expands it back. The authors also argue that this mixing smooths single-gene noise.
- **Conditioning as tokens, plus guidance and priors.** Context (cell line or donor) and perturbation are unmasked tokens prepended to the sequence. Control cells get a neutral "non-targeting" label, which enables classifier-free guidance at sampling. For genetic perturbations, genes found downregulated in other cell lines are fixed to low expression at the start of sampling (biological prior injection).

## 3. Method

### 3.1 Overview

```text
UMI counts (18,080 genes) ─► quantise q(x) ∈ {0..279, OVF} ─► token sequence z
                                         │  forward: mask each token w.p. t
                                         ▼
[ctx token][pert token] + masked z ─► embed ─► random permute ─► group S genes ─► linear ↓
                                         │
                       13-layer bidirectional transformer (RoPE, SwiGLU)
                                         │
                         linear ↑ ─► un-permute ─► logits over 281 levels per gene
                                         │
                 loss: CE on masked positions │ sampling: N reverse steps (256 uncond., 3 cond.)
                 CFG: a = a(cnt) + (w+1)(a(c) − a(cnt)), w = 2 │ optional prior genes fixed low
```

### 3.2 Training and sampling

Training uses AdamW, a global batch of 256, bf16 and EMA weights, on A800 GPUs. Separate models are trained for the unconditional PBMC setting, for each tissue, and for each perturbation task. Reverse sampling follows a cosine timestep schedule, re-masking a fraction of predictions at each step.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Unconditional generation | Parse PBMC control cells; against scDiffusion and scVI; Pearson, Spearman, MMD, 1-Wasserstein, iLISI | Best on all five metrics; MMD 0.0088 vs 0.0178 (scDiffusion) and 0.0343 (scVI); marker patterns and cell-type proportions match, including at 17-subtype resolution with 200k generated cells |
| Cross-tissue / species generation | 8 human tissues from CELLxGENE; mouse ovary, macaque lung, zebrafish embryo, fly brain | Generated cells reproduce major and tissue-specific types (shown qualitatively and in a table of per-dataset metrics) |
| Genetic perturbation | Virtual Cell Challenge H1: 100 held-out test targets; training on 150 H1 targets plus external cell-line data | Best average rank across seven metrics among top VCC entries; lowest MAE (0.052) and highest Pearson-Δ (0.306); not first on every individual metric |
| Ablations | H1 validation | CFG helps (best w = 2); patch size 32 beats 8 (Spearman #DEG 0.405 vs 0.292); prior injection improves direction and Pearson-Δ |
| Cytokine perturbation | Parse 10M PBMC; 4 of 12 donors, 63 of 90 cytokines held out per donor; against PertMean, STATE, scGPT, scVI | Highest average score; first on PDS, Pearson-Δ and Spearman #DEG |

The main takeaway is methodological. A discrete masked-diffusion formulation over full-length quantised counts is a workable generative backbone, and it is competitive on the VCC H1 benchmark with only about 0.6M training cells. The VCC comparison is against challenge leaderboard entries, which differ in how much they were tuned, and the margin is in average rank, not in every metric. The prior-injection step uses knockdown effects from other cell lines at inference, which is extra information that some baselines may not have used. Unconditional "fidelity" is judged by distributional metrics and UMAPs, which the authors note cannot confirm single-cell plausibility or preservation of rare states.

## 5. Related work

- **[STATE](state.md)**: a supervised baseline on the cytokine task. STATE maps control populations to perturbed ones, while Lingshu-Cell models the full conditional distribution p(x | context, perturbation) and samples from it.
- **[scGPT](scgpt.md)**: also a masked-token transformer over binned expression, but trained for representations over a limited token set. Lingshu-Cell uses the masking objective as a true diffusion process over all genes with a count-preserving vocabulary.
- **[TranscriptFormer](transcriptformer.md)**: another generative cell model, autoregressive over (gene, count). Lingshu-Cell avoids imposing a gene order by using order-free masked diffusion.
- **[STACK](stack.md)**: a contemporaneous route to perturbation simulation through in-context prompting with cell sets and a masked-diffusion-like post-training over cells. Lingshu-Cell instead diffuses over the genes of a single cell and conditions on explicit tokens.
- **[scDiffusion](https://doi.org/10.1093/bioinformatics/btae518) / [scVI](https://doi.org/10.1038/s41592-018-0229-2)**: the continuous-space generative baselines that motivate the move to a discrete space.

## 6. Limitations and open questions

- It is not a pretrained foundation model in the usual sense: separate models are trained per tissue and per task, and transfer of one pretrained model across tasks is not shown. Despite its place in this group, the paper does not evaluate cell embeddings.
- Conditioning on donor or cell-line tokens means unseen donors or cell lines cannot be represented without retraining. Generalisation is shown only to unseen donor × perturbation combinations.
- Evaluation is distributional and pseudobulk based. The authors stress that faithful distributions do not imply causal regulatory mechanisms, and that predictions need wet-lab validation.
- The random-permutation gene grouping is fixed at initialisation. How sensitive results are to this choice, and whether biologically informed grouping would help, is not explored.
- No code repository is linked in the text I read.
