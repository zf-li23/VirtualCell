---
node: GeneJepa
status: done
filled: 2026-12-14
---

# GeneJepa

> A self-supervised single-cell encoder that, instead of reconstructing masked counts, predicts the latent representation of a masked gene subset from the visible genes (JEPA), using a Perceiver encoder over unordered gene sets and a Fourier-feature expression tokenizer, pretrained on Tahoe-100M.

| At a glance | |
|---|---|
| Architecture | Perceiver encoder (cross-attention from 512 latents into the gene set, then 24 latent Transformer blocks, d = 768, 12 heads); student/EMA-teacher pair plus an MLP predictor |
| Input | Unordered set of (gene, value) pairs; token = learnable gene embedding concatenated with a Fourier-feature embedding of the continuous log-normalized, z-scored expression (no binning) |
| Objective | Cosine loss between the predicted and the teacher's embedding of a masked target block (~45% of genes), plus VICReg variance and covariance terms |
| Scale | Pretrained on Tahoe-100M (over 100M cells) with a 58,994-gene vocabulary on 4 H100 GPUs; parameter count not reported |

## 1. Problem and motivation

scGPT-style foundation models tokenize genes (often with binned expression), impose an order on what is really a set, and pretrain by reconstructing masked tokens. The authors argue this objective is misaligned with scRNA-seq: it spends capacity on reproducing noisy, zero-inflated counts and can latch onto batch- or lab-specific low-level statistics, which yields good in-domain scores but brittle transfer. Their premise is that a model should be judged by whether it captures the rules governing co-expression and state transitions, not by whether it reproduces every read count.

## 2. Core idea

1. **Predict in embedding space (JEPA).** A cell's expressed genes are randomly split into a context block and a single large target block. The student encodes the context; a predictor MLP maps the context embedding to a guess of the target embedding; an EMA teacher encodes the target block to supply the label. Because the loss lives in representation space, the model is not pushed to model count noise, and no order, vocabulary binning, likelihood or contrastive negatives are needed. The predictor receives no information about which genes are in the target, so it cannot shortcut by gene identity; the context embedding has to summarize the whole cell state.
2. **Separate "reading" from "thinking" (Perceiver).** One cross-attention layer reads a variable-length gene set into a fixed latent array, and all deep computation happens among the latents. Compute for the deep stack does not grow with the number of expressed genes. This also enables test-time scaling: genes can be read in successive chunks (ordered by variability) through the same cross-attention block, refining the latent state before running the latent stack once.

## 3. Method

### 3.1 Overview

```text
 cell = {(gene_i, value_i)}  --random split-->  context block | target block (~45%)

 context --tokenizer--> student Perceiver --mean pool--> z_ctx --predictor MLP--> z_hat
 target  --tokenizer--> teacher Perceiver (EMA of student, stop-grad) --> z_tgt

 loss = cosine(z_hat, z_tgt) + VICReg variance + covariance on the batch of z_hat

 Perceiver: latents(512 x 768) <-cross-attn- gene tokens ; 24 latent self-attn blocks ; mean pool
```

### 3.2 Tokenizer

Gene identity uses a learnable embedding. The scalar expression value is projected onto 64 log-spaced sinusoidal frequencies (sin and cos), and an MLP maps this vector to the value embedding. The two halves are concatenated and passed through a projection with LayerNorm and GELU. Expression is log1p-transformed and standardized with global mean and standard deviation precomputed from the training data.

### 3.3 Encoder, masking and teacher

- Cross-attention is computed in chunks over keys and values with an online softmax kept in float32, so very large gene sets do not materialize a full attention matrix.
- Masking: genes are randomly permuted, about 45% form one target block, with minimum sizes for context (512 genes) and target. One large target block per cell gave the most stable training.
- The teacher's EMA decay follows a cosine schedule from about 0.992 to 0.9995, so the teacher tracks the student early and stabilizes later.

### 3.4 Downstream use and zero-shot knockout

All evaluations use the frozen encoder with simple readouts (logistic regression, kNN or ridge). For in silico knockout, a direction per gene is computed in embedding space and added to a control cell's embedding: either the mean difference between "mutant-like" and "wild-type-like" cells in Tahoe-100M (based on cell-line metadata or expression-quantile proxies), or, label-free, the mean shift caused by deleting gene g from each cell's input. Consequences are read out with a ridge regression from embedding to a pathway score, without decoding to counts.

## 4. Results

Baselines are scGPT and UCE used as frozen feature extractors with the same readout protocol.

| Task | Setting | Main result |
|---|---|---|
| Cell type identification | PBMC3k, frozen embeddings | Linear probe macro-F1 0.69 / accuracy 0.68 vs scGPT 0.23 / 0.20; kNN 0.38 / 0.52 vs 0.25 / 0.37 |
| Cell type identification | HLCA, linear probe and k-means | Shown as confusion matrix and per-class F1; per-class F1 correlates with class size (Spearman 0.85); no headline number or baseline comparison in the text |
| Dose regression | sci-Plex v3 pseudobulk, ridge on embeddings | Lowest RMSE/MAE/MedAE among GeneJepa, scGPT and UCE; only model below the global-median baseline (rRMSE 0.94) |
| Drug response in primary cells | NeurIPS 2023 Open Problems PBMC task (255 test profiles, 18,211 genes), ridge on [cell embedding, Morgan fingerprint, log dose] | Row-wise cosine 0.3698, Pearson 0.3509, Spearman 0.3431; cosine beats mean-across-cell-types (0.3017) and an OP2-style baseline (0.3289) |
| Test-time scaling | PBMC68k, fixed probe | Macro-F1 rises from about 0.02 with one read to about 0.35 with four reads, matching the full input; about 26 ms per cell with flat memory |
| Zero-shot TP53 knockout | Tahoe-100M; label-free direction built on 30k cells, tested on 20k | Median 27.17% shrinkage of distance to the ablated embedding, alignment cosine 0.691; pathway readout decreases monotonically with step size |

The most distinctive contribution is the objective and architecture rather than the benchmark numbers. The evaluations are thin for a foundation model: the comparisons are mostly against scGPT (UCE only in dose regression), the cell-type benchmarks are small, and the Open Problems result uses a ridge probe whose comparison set does not include the challenge's top models. The knockout analysis only shows that adding a direction moves embeddings along that direction; the label-free variant is close to circular, since the direction is defined by the same deletion it is tested on.

## 5. Related work

- **[scGPT](scgpt.md)**: the main contrast. GeneJepa replaces masked token reconstruction with latent prediction, drops gene ordering and expression binning, and is compared against scGPT on every task.
- **[UCE](uce.md)**: another frozen-embedding baseline, used in the dose regression comparison.
- **[I-JEPA](https://doi.org/10.1109/CVPR52729.2023.01499) / [VICReg (vision)](https://arxiv.org/abs/2105.04906)**: the direct methodological sources: the context-to-target latent prediction with an EMA teacher, and the variance-covariance regularizer against collapse.
- **[STATE](state.md)** and **[Tahoe-x1](tahoe-x1.md)**: also pretrained on Tahoe-100M. STATE's SE module is likewise motivated by perturbation sensitivity but still reconstructs expression, and STATE models perturbations explicitly with a set-level transition model, whereas GeneJepa only offers embedding arithmetic for perturbations.

## 6. Limitations and open questions

- Acknowledged by the authors: pretraining is dominated by cancer cell lines; there is no explicit batch-correction term; knockout results are evaluated only in latent space.
- Model size (parameter count), training duration and compute budget are not stated in the main text.
- The paper describes Tahoe-100M as covering about 1,000 cancer cell lines and over 3,000 compounds, which does not match how other papers (e.g., STATE) describe the dataset (50 cell lines). It is unclear which subset or version was used.
- There is no ablation separating the contributions of the JEPA objective, the Perceiver and the Fourier tokenizer, so the central claim that latent prediction beats reconstruction is not tested directly against a reconstruction model with the same architecture and data.
- Perturbation prediction relies on probes (ridge on embeddings plus a fingerprint); there is no generative path back to gene expression, so DEG-level evaluation, as in Cell-Eval, is not possible.
