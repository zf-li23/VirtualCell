---
node: CLM-Access
status: done
filled: 2026-12-14
---

# CLM-Access

> CLM-Access keeps every one of 1.15 million unified cCREs as input by cutting the genome-ordered peak vector into about 2,000 fixed patches, one token each, and pretrains a small BERT-style Transformer to reconstruct masked binary peak values with BCE.

| At a glance | |
|---|---|
| Architecture | Transformer encoder, 8 blocks, 256-d, 8 heads, FlashAttention-2; about 12 million parameters in the Transformer; single-layer linear peak decoder |
| Input | Binarised accessibility over 1.15 million cCREs, sorted by genome position and split into 1,998 patches (~575 cCREs each). Token = patch ID embedding + linear projection of the patch's padded binary peak vector, with a [CLS] token |
| Objective | Masked peak reconstruction (only peak values masked, patch tokens kept), BCE at peak level |
| Parameters | about 12M (Transformer) |
| Training data | Human-scATAC database of about 2.8 million cells mapped onto one unified cCRE reference |

## 1. Problem and motivation

scATAC-seq data have 10^5–10^6 candidate cCREs, extreme sparsity and near-binary values, and there is no standard reference of regions comparable to a gene list. Existing pipelines typically pre-filter more than 80% of cCREs (highly variable peaks, as in MultiVI or scButterfly), losing information. Transcriptomic foundation models treat genes as tokens, which does not scale to a million regions. The authors set out to find how to tokenise, mask and train a foundation model that uses all cCREs. They report that the obvious recipes (keeping only accessible peaks, or filtering highly variable peaks) failed to train in their hands.

## 2. Core idea

- **Patch the genome, not the genes.** As in Vision Transformers, about 575 consecutive cCREs form one patch token. The sequence length becomes about 2,000 regardless of sparsity, and every cCRE is still visible through the patch's peak-value embedding. Unlike TF-IDF or zero-pruning, nothing is filtered or recomputed per batch.
- **Fine-grained loss inside coarse tokens.** Summing peaks within a patch loses information and trains poorly. Instead, each peak is binarised and kept individually, and the loss is BCE per masked peak. Only peak values are masked. Masking patch tokens as well made training too hard.

## 3. Method

### 3.1 Overview

```text
2.8M cells ──unified peak calling + mapping──> cell × 1.15M cCRE matrix ──binarise
        │ sort cCREs by genomic position, split into 2,000 patches (~575 each;
        │ patches crossing chromosomes are adjusted → 1,998 tokens)
        ▼
for each patch i:  E_i = PatchEmb(i) + Linear(padded binary peak vector of patch i)
sequence: [CLS] E_1 ... E_1998
        │ mask a subset of peak values (patch tokens kept)
        ▼
8 × Transformer block (256-d, 8 heads, bidirectional)
        │
   linear peak decoder ──> masked peak probabilities (BCE)
        │
downstream: [CLS] embedding → batch correction / annotation /
            RNA prediction / joint RNA+ATAC integration
```

### 3.2 Design exploration

The paper's main content is a set of ablations on a 370,000-cell dataset processed with the scCLIP pipeline, scored by NMI/ARI of zero-shot embeddings:

- **Binarisation and patch size**: without binarisation (summed intensities), training barely converges. Smaller patches (more tokens) keep more information but cost more. They compared 1k, 2k and 5k patches and TAD-based patches (14k).
- **Loss**: Strategy 1 (sum then binarise per patch, MSE or BCE at patch level) vs Strategy 2 (binarise each peak, BCE at peak level). Strategy 2 was best at a sequence length of only 2,000.
- **Masking**: masking patch tokens and peaks jointly hurt. Masking peaks only was stable.
- **Scale**: medium-sized models did best (larger ones gave diminishing returns). Downstream performance rose roughly linearly with pretraining data size.

### 3.3 Downstream fine-tuning

- Batch correction: zero-shot [CLS] embeddings, then fine-tuning with batch information.
- Multimodal integration: concatenates linearly mapped ATAC features with 2,000 HVG RNA features, adds modality marker tokens, and jointly optimises the ATAC reconstruction task with a [CLS]-based task that recovers the HVG expression (weighted multi-task loss).

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Cell type annotation | GSE219281 (~70k cells) | Accuracy 0.764, macro F1 0.544 vs scATAnno 0.728 / 0.361 and Cellcano 0.706 / 0.343 |
| Cell type annotation | GSE181346 (~70k cells) | Accuracy 0.747, macro F1 0.674 vs scATAnno 0.683 / 0.547 and Cellcano 0.629 / 0.396 |
| RNA expression prediction | Paired PBMC multiome from a multi-omics benchmark | Pearson 0.9175, RMSE 1.42 vs BABEL 0.9101 / 1.53 and MultiVI 0.8845 / 3.58 |
| Batch correction | 4 PBMC scATAC datasets | Zero-shot better than PCA and Harmony, and better still after fine-tuning with batch labels (shown as figures) |
| Multimodal integration | 4 datasets, vs 4 methods (including MultiVI, MIRA, Multigrate) | Best overall (shown as figures) |

The useful takeaway is the design study: on near-binary, million-dimensional data, keeping all peaks through patching plus a per-peak BCE loss trained well, while patch-level aggregation and joint masking did not. The downstream evidence is limited. Each task uses only one to four datasets. Baselines are few, and no other scATAC foundation model is compared (GET is explicitly excluded). The RNA-prediction margin over BABEL is small, and the Pearson figure is likely dominated by between-gene variation (how it is computed is not stated). Batch correction and integration are reported only as figures.

## 5. Related work

- **[scCLIP](https://openreview.net/pdf?id=KMtM5ZHxct)**: the closest technical ancestor. It also partitions peaks into patch regions for a Transformer, but was trained on much smaller data. CLM-Access adopts patching for a pretraining-scale foundation model and uses scCLIP's processed data for its ablations.
- **[EpiAgent](epiagent.md) / [EpiFoundation](epifoundation.md)**: keep only accessible regions as tokens. CLM-Access argues this loses information (and reports it could not train such inputs) and instead keeps all cCREs through patching.
- **[ChromFound](chromfound.md)**: also feeds the whole genome, but with one token per OCR and Mamba for length. CLM-Access shortens the sequence by grouping 575 peaks per token, trading region-level resolution for a tiny model.
- **[CLM-X](clm-x.md)**: the same group's multimodal successor. It reuses CLM-Access's 2.8M-cell corpus and patch tokenisation unchanged as its ATAC branch, adding scRNA-seq through a multiway Transformer.
## 6. Limitations and open questions

- Patches are fixed blocks of about 575 genome-ordered cCREs, so their boundaries have no biological meaning (TAD patches were tried but not adopted). Token embeddings are per patch, so region-level interpretation is indirect.
- The cCRE reference is fixed. New datasets must be mapped onto it, and the paper defers details of building the database to the supplement, which I did not have.
- The text does not specify the mask ratio, how the decoder maps token outputs to the roughly 575 peaks per patch, or the exact zero-shot evaluation protocol. The paper also refers to "cCRE and ranking embedding layers", which seems inconsistent with the patch and peak-value embedding described elsewhere.
- Human only. The authors list cross-species unification and more modalities as future work.
- The tables comparing patch sizes, losses, masking and scale did not survive text extraction intact, so I could only record the qualitative conclusions.
