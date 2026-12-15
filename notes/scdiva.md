---
node: ScDiVa
status: done
filled: 2026-12-14
---

# ScDiVa

> A bidirectional transformer trained as a masked discrete diffusion model, in which gene tokens are progressively replaced by an absorbing [MASK] state (read as dropout-like non-detection) and the model recovers both which gene was lost and its expression value, giving a non-autoregressive generative alternative to scGPT-style models.

| At a glance | |
|---|---|
| Architecture | 12-layer bidirectional transformer encoder, RoPE attention, SwiGLU, Pre-RMSNorm; a latent anchor token [LAT]; ~94.5M parameters |
| Input | Top 1,200 genes per cell chosen and ordered by entropy-normalised serialisation (expression divided by population-level gene entropy); embedding = gene identity + expression value, no absolute position |
| Objective | Dual denoising loss on masked positions: cross-entropy for gene identity + MSE for expression value; masking rate t ~ U(0,1) per cell |
| Parameters | about 94.5M |
| Training data | 59,162,450 cells from a proprietary multi-tissue corpus; vocabulary 41,818 genes; four epochs |

## 1. Problem and motivation

The authors identify two mismatches in existing single-cell foundation models. The "sequence–set" mismatch: autoregressive models (scGPT-style generation) impose an artificial gene order on what is really an unordered multiset with symmetric regulatory interactions. The "discrete–continuous" mismatch: token-based models capture which genes are present but struggle to reproduce precise expression levels, while continuous models (scVI, Gaussian diffusion such as scDiffusion) do not model the discrete appearance and disappearance of gene detections well. Masked discrete diffusion, recently shown in language (LLaDA) to be a viable alternative to autoregression, offers a way to address both.

## 2. Core idea

1. **Absorbing-state corruption as dropout.** In the forward process each gene token independently stays itself with probability 1−t or becomes [MASK] with probability t. Losing a token is a natural analogue of a gene not being detected. Sampling t uniformly per cell exposes the model to the whole range of sparsity, from almost complete profiles to 90%+ masked, which the authors present as robustness to sequencing-depth variation.
2. **Jointly recover identity and value.** At each masked slot the model predicts the gene (classification over the vocabulary) and its expression (regression). This makes the model responsible both for "which events occur" and for "how much", which the authors call rank and value fidelity.
3. **Choose informative tokens under a fixed budget.** Ranking genes by raw expression fills the context with housekeeping genes. Dividing expression by the gene's population-level Shannon entropy promotes cell-specific genes into the 1,200-token window.

## 3. Method

### 3.1 Overview

```text
cell (log-normalised) ──► score r_k = v_k / (H(g_k)+ε) ──► top 1,200 genes, serialised by score
   ▼
h0 = emb_gene(g) + emb_value(v)      + [LAT] anchor token
   │  forward diffusion: each token → [MASK] with prob t,  t ~ U(0,1)
   ▼
12-layer bidirectional transformer (RoPE, SwiGLU, RMSNorm)
   ├── masked slots ──► gene identity (CE) + expression value (MSE)
   └── [LAT] ──► cell embedding z_lat (global prompt for denoising)
inference: one-step denoising by default; multi-step (e.g. 32 steps) available
```

### 3.2 Latent anchor token

[LAT] aggregates global information via self-attention and acts as a global prompt during denoising, which the authors argue stabilises reconstruction when most tokens are masked. Its final hidden state is used as the cell representation in downstream tasks.

### 3.3 Order handling

The model uses RoPE (relative positions) on top of a deterministic serialisation, so it is not strictly permutation-invariant; the authors claim only that it reduces ordering bias compared with autoregressive factorisation, because every position conditions on bidirectional context.

### 3.4 Downstream adaptation

- Integration: fine-tune the full encoder with reconstruction, gradient-reversal batch adversary, and supervised contrastive loss when labels exist.
- Annotation: freeze the first eight layers, fine-tune the last four with an MLP head; "zero-shot" means frozen backbone with only an MLP head trained.
- Perturbation: a dedicated [PERT] token, regression head with signal-weighted MSE and a DE-aware ranking term, perturbation-level splits.
- Regulatory hypotheses: gene association networks from attention statistics.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Rank–value reconstruction | One-step denoising on four datasets, vs Geneformer, GeneMamba and others | Highest rank (Spearman) correlation, e.g. Immune 0.970 and PBMC12k 0.812 (about +14–15% over the next model); Geneformer and GeneMamba have high BLEU but weaker rank structure |
| Multi-batch integration | COVID-19, Immune, PBMC12k, Perirhinal Cortex, BMMC | Against the original baselines, best Avg-batch on four of five and best Avg-bio on four of five; with newer baselines added, not uniformly best (CellFM and others win some) |
| Annotation, fine-tuned | hPancreas, MS, Myeloid, Myeloid b | hPancreas accuracy 0.986, macro-F1 0.7919; MS macro-F1 0.7271 vs GeneMamba 0.5342 |
| Annotation, frozen backbone | Seven datasets | Mean accuracy 0.914, macro-F1 0.841; above scGPT and Geneformer, competitive with CellFM |
| Perturbation | Adamson (87 single), Norman (131 double); standard, centred and DE-aware metrics | Improves learned perturbation modelling on centred and DE-aware metrics, but the simple Additive baseline remains very strong on Norman |
| Regulatory hypotheses | SPI1 attention neighbourhood | 4 of top-20 neighbours are curated targets (odds ratio 10.6, Fisher p = 1.1e-3) |

The paper is notably careful about its own limits: it reports when newer baselines beat it on integration, includes simple no-change and additive controls for perturbation, and frames attention networks as hypotheses. The core contribution is the training formulation rather than a decisive benchmark win.

Cautions: the pretraining corpus is proprietary and the training code is not released (only weights), so the 59M-cell training cannot be reproduced; "zero-shot" annotation still trains a classifier head; multi-step diffusion is shown qualitatively, and one-step denoising is used for all reported numbers.

## 5. Related work

- **[scGPT](scgpt.md)**: the autoregressive-style generative model whose imposed gene order ScDiVa argues against; scGPT's iterative confidence-ordered generation is in fact close to masked diffusion, and ScDiVa makes the diffusion view explicit and adds identity prediction.
- **[Geneformer](geneformer.md)**: rank-based token modelling; ScDiVa keeps identity prediction but adds value regression and replaces pure expression ranking with entropy-normalised ranking.
- **[GeneMamba](genemamba.md)** and **[CellFM](cellfm.md)**: the strongest recent baselines in the reconstruction, integration and annotation tables.
- **[scDiffusion](https://doi.org/10.1093/bioinformatics/btae518)**: a continuous Gaussian diffusion model for single-cell generation, the contrast motivating discrete absorbing-state diffusion.

## 6. Limitations and open questions

- The masking corruption models only one aspect of shallow sequencing (loss of detection), not global count thinning, capture efficiency or amplification bias; the authors say so explicitly.
- The generative capability is evaluated mainly as one-step reconstruction of masked tokens; unconditional or conditional generation of whole new cells is not benchmarked.
- The entropy-normalised selection fixes which 1,200 genes are visible, so genes outside that window cannot be predicted from a cell's context.
- Proprietary data and missing training code limit reproducibility and make contamination with downstream datasets hard to rule out.
- How exactly the identity of a masked slot is defined when tokens are serialised by score (i.e. whether position carries information about the hidden gene) is not fully clear from the main text.
