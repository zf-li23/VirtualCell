---
node: GeneMamba
status: done
filled: 2026-12-14
---

# GeneMamba

> Swaps the Transformer for a bidirectional Mamba (selective state space) backbone so that rank-ordered gene sequences can be modelled in linear time, pretrained on ~30M CELLXGENE cells with next-gene prediction plus a pathway-aware contrastive loss on gene embeddings.

| At a glance | |
|---|---|
| Architecture | 24 BiMamba blocks, hidden 512: one shared-weight Conv + selective SSM scans the sequence forwards and backwards, states fused by a learnable gate |
| Input | Genes ranked by expression normalised by library size and each gene's non-zero median (Geneformer-style); top 2,048 (or 4,096) genes; vocabulary 25,426 |
| Objective | Next-gene prediction from the forward stream only + InfoNCE pathway loss pulling together genes sharing a pathway (weight γ = 0.1) |
| Parameters | 131.48M |
| Training data | 29,849,897 human cells (from 50.7M raw CELLXGENE profiles); 5 epochs on 4 A100 80 GB GPUs, ~3 weeks |

## 1. Problem and motivation

Self-attention costs O(n²) in the number of genes, which becomes prohibitive for transcriptome-length inputs. Linear-time state space models (SSMs) such as Mamba fix the cost but scan in one direction, imposing a sequential bias on gene co-expression, which is essentially order-agnostic (graph-structured, permutation-invariant). The authors frame the dilemma as: Transformers are permutation-equivariant but quadratic; unidirectional SSMs are linear but order-dependent. A second motivation is that prior biological knowledge such as pathways is rarely used during pretraining, or is used only as rigid labels.

## 2. Core idea

- **Bidirectional, shared-weight Mamba.** Each block runs the same Conv + selective SSM over the sequence and over its reversal, maps the reverse states back to the original positions, and fuses the two with a sigmoid gate. This keeps O(L) cost while giving every position context from both sides, which the authors describe as approximating permutation equivariance.
- **Causal supervision kept causal.** The pretraining signal is next-gene prediction over the ranked list (as in [tGPT](tgpt.md)). To avoid leaking future tokens, the loss is computed from the forward stream before fusion; the reverse stream and fused embeddings serve downstream tasks and the pathway loss.
- **Pathway-aware contrastive regularisation.** An InfoNCE loss treats genes that share at least one curated pathway as positives, nudging gene embeddings towards functional groupings as a soft prior.

## 3. Method

### 3.1 Overview

```text
counts → ÷ library size → ÷ gene's non-zero median (t-digest) → rank
   │ top 2,048 genes as tokens
   ▼
N × BiMamba block:
   forward:  Conv → selective SSM  (h_t)
   reverse:  same Conv/SSM on reversed sequence (ĥ_t), re-aligned
   gate z_t = σ(W[h_t; ĥ_t]) → fuse → nonlinearity → projection
   │
   ├─ forward-stream r_t → softmax → next gene g_{t+1}   (NLL)
   └─ fused gene embeddings → pathway InfoNCE (γ = 0.1)
fine-tuning: MLP head on embeddings (annotation, integration)
```

### 3.2 Data and training

Starting from 50,689,395 CELLXGENE cells, only primary data were kept (removing 41%), genes were filtered to 22,053 human protein-coding or miRNA genes, and cells with fewer than 200 genes removed, leaving 29,849,897 cells. Training used AdamW (learning rate 5e-5), global batch size 96 on 4 GPUs with DDP, for 5 epochs.

### 3.3 Downstream use

Annotation and multi-batch integration fine-tune an MLP head; gene rank reconstruction uses the model's next-gene likelihoods to regenerate a cell's ranked list; gene correlation analyses use gene embeddings.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Cell type annotation | hPancreas | Accuracy 0.9713, macro F1 0.7710 (scGPT 0.7632, Geneformer 0.7450) |
| Cell type annotation | Myeloid / Myeloid_b (rare types removed) | Myeloid: best accuracy 0.6607 and macro F1 0.3650; Myeloid_b: best accuracy 0.9603 but macro F1 0.9235 below scFoundation 0.9569 |
| Multi-batch integration | PBMC12k, COVID-19, perirhinal cortex vs. Harmony, Seurat, scVI and foundation models | Reported as the best balance of batch correction and biology preservation (table values not legible in the available text) |
| Gene rank reconstruction | PBMC12k vs. Geneformer and unidirectional GeneMamba_U | Bidirectional model reconstructs ranks better than GeneMamba_U; Geneformer is good at top-ranked genes but weaker on low-ranked ones |
| Efficiency | ~130M-parameter Transformer, FlashAttention, GeneMamba | Seconds per sample at 2,048 / 4,096 / 8,192 genes: GeneMamba 0.128 / 0.239 / 0.489 vs. Transformer 0.223 / 0.603 / 1.890 (up to 3.87× faster); FLOPs 55.4% / 43.9% / 31.2% of Transformer |
| Ablation (size) | 12-layer/256-d, 24/512, 48/768 on hPancreas | 24-layer baseline 97.1% accuracy; 48 layers only 97.2% at 210% training time; 12 layers 96.1% |

The takeaway is mostly about efficiency: a bidirectional SSM is substantially faster than attention at long gene sequences and reaches accuracy comparable to Transformer-based foundation models. Performance claims should be read cautiously: margins on annotation are small, results are on a handful of datasets, the full pathway-loss ablation was not run (only its training curve is shown), and the default context of 2,048 genes is the same length Geneformer already handles with attention, so the efficiency advantage is not exercised at transcriptome scale in the downstream experiments.

## 5. Related work

- **[tGPT](tgpt.md)**: same pretraining signal (autoregressive next-gene prediction over a ranked list); GeneMamba replaces the causal Transformer with a bidirectional SSM and adds pathway supervision.
- **[Geneformer](geneformer.md)**: source of the median-normalised rank encoding and the main baseline for rank reconstruction; Geneformer uses masked prediction with attention.
- **[scHyena](schyena.md)**: earlier attempt to replace attention with a subquadratic long-sequence operator (bidirectional Hyena) for single cells; scHyena keeps continuous values over all genes, GeneMamba uses ranked tokens.
- **[AIDO.Cell](aido-cell.md)**: argues the opposite position, that subquadratic architectures add inductive biases and that dense attention (made feasible by FlashAttention) should be used for full-length input.

## 6. Limitations and open questions

- The authors note that ~30M cells may underrepresent rare states, the model is transcriptomics-only, and interpretability remains hard.
- Which pathway database defines the positive pairs is not stated in the available text.
- The bidirectional design still scans a ranked order, so "approximate permutation equivariance" is a claim rather than a measured property; no test shuffles gene order.
- Next-gene prediction uses only the forward stream, so the reverse stream receives gradient only through the pathway loss; how much it learns is unclear.
- Table values for integration and reconstruction metrics could not be read reliably from the extracted text, so only qualitative statements are given for those tasks.
