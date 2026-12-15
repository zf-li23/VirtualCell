---
node: CLM-X
status: done
filled: 2026-12-14
---

# CLM-X

> CLM-X is a BEiT-3-style multiway Transformer for scRNA-seq and scATAC-seq: attention is shared, while feed-forward experts are specific to RNA, ATAC or paired inputs. It is pretrained in stages with masked reconstruction (RNA only, then ATAC only, then paired data with cross-conditional masking), so one encoder accepts RNA-only, ATAC-only or paired cells and can use abundant unpaired data.

| At a glance | |
|---|---|
| Architecture | Multiway Transformer, 12 pre-norm blocks, 8 heads, d = 512. Shared multi-head self-attention plus three FFN experts (R-FFN, A-FFN, RA-FFN) routed by input type. Single-layer decoders for RNA bins and ATAC peaks |
| Input | RNA: up to 2,000 non-zero gene tokens (60k vocabulary) + per-cell rank-preserving expression bins (B = 50), scGPT-style. ATAC: 1,998 genome-ordered patches of about 575 binarised cCREs over a 1.15M-cCRE reference (CLM-Access tokenisation). Paired cells concatenate both, up to about 4,000 tokens |
| Objective | Masked value reconstruction (MSE on RNA bins, peak-wise BCE on ATAC): 15% masking in unimodal stages; 50% in the paired stage, where ATAC is reconstructed given RNA and then RNA given ATAC |
| Parameters | not reported |
| Training data | 36 million scRNA-seq cells (CELLxGENE), 2.8 million scATAC-seq cells (the CLM-Access corpus), 370k paired RNA–ATAC cells (from scCLIP) |

## 1. Problem and motivation

Multimodal integration methods (MultiVI, Multigrate, MIRA, scJoint, scBridge, scMoMaT) are task-specific, rely on modality-specific filtering (HVGs, highly variable peaks) and are trained on small datasets. Foundation models exist for each modality separately (scGPT, Geneformer, scFoundation for RNA; GET, EpiAgent, CLM-Access for ATAC). The few joint RNA–ATAC models (scCLIP, SCARF) use contrastive objectives, which, as the authors argue, mostly align paired instances rather than transfer complementary information, are tied to one modality pair, and depend on paired data, which is scarce. The authors wanted one flexible encoder that handles unimodal and paired inputs, exploits large unimodal corpora, and learns cross-modal dependencies generatively.

## 2. Core idea

- **Multiway Transformer (from BEiT-3).** Every block shares one attention module across modalities but routes tokens to an RNA, ATAC or fusion FFN expert. Shared attention lets knowledge from the 36M RNA cells and 2.8M ATAC cells transfer into the paired setting. Separate experts preserve each modality's specifics.
- **Harmonised token + value representation.** Both modalities become sequences of up to 2,000 (identity token, value) pairs: genes with binned expression, or genome patches with binary peak vectors. Paired cells are one concatenated context, so cross-modal interaction is plain self-attention.
- **Conditional cross-modal masking instead of contrastive learning.** In the paired stage, masking ATAC and reconstructing it from visible RNA, then the reverse, teaches the model to translate in both directions. That is why translation is its strongest task.

## 3. Method

### 3.1 Overview

```text
RNA cell:  gene tokens (≤2,000 non-zero, global order) + per-cell rank bins (B=50)
ATAC cell: 1.15M cCREs → binarise → genome order → 1,998 patches (~575 cCREs, padded to 600)
           token = patch-ID embedding + Linear(binary peak vector)
paired:    [ATAC tokens ; RNA tokens]  (≤ ~4,000)
        │
12 × multiway block:  shared MHSA  →  FFN expert by input type {R, A, RA}
        │
   ├─ RNA decoder: masked bin values (MSE)
   └─ ATAC decoder: each patch → 600 peak logits (BCE on masked peaks)

stage-wise pretraining (shared MHSA carried through):
   Stage-R  : RNA-only, mask 15%
   Stage-A  : ATAC-only, mask 15%
   Stage-RA : paired, mask 50%; phase I mask ATAC | RNA visible,
              phase II mask RNA | ATAC visible
        │
fine-tuning heads on <cls> or token outputs: batch correction, fusion,
translation, annotation, perturbation (RNA-only)
```

### 3.2 Tokenisation

RNA follows scGPT: per-cell equal-frequency bins of non-zero counts, so value semantics are comparable across cells. If a cell has more than 2,000 non-zero genes, it is subsampled deterministically. ATAC follows CLM-Access exactly: every cCRE is kept through fixed genome-ordered patches, patches crossing chromosomes are trimmed, and peak values are binarised. Downstream datasets map their own peaks onto the 1,154,464-cCRE reference by any-overlap.

### 3.3 Fine-tuning

Light heads on the pretrained encoder: batch correction and fusion regress HVG expression from the <cls> embedding (MSE); translation predicts the target modality from the observed one (full peak set, or all genes / 2,000 HVGs); annotation uses a classifier on fused embeddings; perturbation is RNA-only, regressing post-perturbation expression conditioned on the perturbed gene.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Batch correction | PBMC D1–4 (4 batches), BMMC D5 (13 batches), PBMC D6–7; vs MultiVI, scMoMaT, Multigrate, MIRA, scGPT | Highest mean NMI, bASW and overall on each benchmark. Overall score up 5.9–35.0% over multimodal baselines and 11.6% on average over scGPT. The zero-shot embeddings are already meaningful |
| Modality fusion | D1–7; vs MultiVI, SCOIT, Multigrate, MIRA | Overall 0.730; ARI 0.658, NMI 0.716, cLISI 0.977, cASW 0.569; 1.8–16.4% above baselines. The fused embedding beats CLM-X's own RNA-only and ATAC-only embeddings |
| RNA → ATAC translation | D1–7, 80/20 split, full peak set; vs BABEL, MultiVI, CMAE | Lowest RMSE on all 7 datasets and highest mean PCC. AUROC 0.959 vs MultiVI 0.968 |
| ATAC → RNA translation | All genes / 2,000 HVGs | Highest PCC on 6/7 datasets (all 7 for HVGs) and lowest RMSE on all 7. CMAE is second in mean PCC (0.787) |
| Cell type annotation | PBMC D1–4, 80/20 split; vs Seurat WNN, scGPT, scBridge, scJoint | Accuracy 91.88%, macro F1 88.24% (RNA-only 86.86%, ATAC-only 67.45%; WNN 85.44%, scGPT 74.94%, scJoint 58.14%). Recovers rare IL1B+ monocytes (recall 82.35%) that WNN, scGPT and scJoint miss entirely |
| Unseen genetic perturbations | Adamson, Replogle K562, Replogle RPE1; vs GEARS, scGPT | Best DE20 Pearson on all three (+0.003, +0.020, +0.129 over the best baseline). Best Δ Pearson on both Replogle sets. Near-tied with GEARS on Adamson (0.742 vs 0.747) |

The idea to keep is cross-conditional masked reconstruction on a multiway backbone. Compared with CLIP-style alignment, it gives a generative cross-modal model that also improves translation, and the shared attention lets unimodal corpora carry most of the pretraining load. Caveats: the paired pretraining data (370k cells from scCLIP) are described in the introduction as simulated pairs. All downstream datasets are PBMC/BMMC from standard multiome benchmarks with per-dataset fine-tuning. Translation is evaluated within-dataset (80/20 cell split), not across datasets. The perturbation task uses only the RNA branch, so it tests the RNA pretraining rather than multimodality, and some margins are very small.

## 5. Related work

- **[CLM-Access](clm-access.md)**: same group. CLM-X reuses its 2.8M-cell ATAC corpus and its patch tokenisation unchanged, and adds an RNA branch and a fusion expert on top.
- **[scGPT](scgpt.md)**: source of the RNA tokenisation (gene tokens + per-cell value bins) and a baseline for batch correction, annotation and perturbation.
- **[SCARF](scarf.md)**: the main contrast. SCARF uses two encoders aligned by contrastive loss on 2.7M real paired cells. CLM-X uses one shared-attention encoder with generative cross-conditional masking, and leans on unpaired corpora plus a smaller paired set.
- **[scCLIP](https://openreview.net/pdf?id=KMtM5ZHxct)**: provides the paired pretraining data and the original patch idea, and is a contrastive RNA–ATAC predecessor.
- **[BEiT-3](https://doi.org/10.1109/CVPR52729.2023.01838)**: the vision–language architecture (multiway Transformer + masked data modelling) that CLM-X transfers to omics.

## 6. Limitations and open questions

- The authors note that fixed-length packing (2,000 tokens per modality) compresses information and may under-represent rare features. Genome-ordered patching may miss higher-order and long-range regulatory organisation. Imbalanced corpora can bias representations, and long-context fusion is costly.
- The introduction calls the 370k paired cells "simulated" data from scCLIP. How they were simulated, and whether the fusion expert learns real RNA–ATAC coupling or artefacts of simulation, is not discussed in the main text.
- RNA genes beyond the first 2,000 non-zero (in a fixed global order) are dropped for high-depth cells, which may bias which genes are seen.
- No code repository is given in the text I read.
- With only PBMC/BMMC benchmarks, generalisation to other tissues, or to cross-dataset translation, is untested.
