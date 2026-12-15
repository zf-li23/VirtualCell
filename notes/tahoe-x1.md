---
node: Tahoe-x1
status: done
filled: 2026-12-14
---

# Tahoe-x1

> A scGPT-style masked-expression foundation model scaled to 3B parameters by making training 3-30x more compute-efficient, pretrained on up to 266M cells including the Tahoe-100M drug-perturbation atlas (with an optional drug token), and evaluated on cancer-oriented gene and cell tasks plus perturbation prediction when its embeddings are fed to STATE's transition model.

| At a glance | |
|---|---|
| Architecture | Pre-Norm Transformer encoder (32 layers for Tx1-3B) with a gene-aware and a cell-aware expression decoder; family of 70M, 1.3B and 3B models |
| Input | Fixed-length sequence of randomly sampled expressed genes: gene identity embedding + binned expression embedding + mask embedding; `<cls>` token and an optional `<drug>` token initialized from Morgan fingerprints |
| Objective | MSE regression of binned expression at masked positions (50% mask ratio), equally weighted between a token-level head and a cell-embedding-only head |
| Parameters | 70M, 1.3B, 3B |
| Training data | Up to 266M cells from Tahoe-100M, Arc scBaseCount and CZ CELLxGENE; vocabulary of about 67,000 coding and non-coding genes |

## 1. Problem and motivation

Oncology is full of data-limited settings (small cohorts, costly assays), which is where pretrained foundation models should help most. Existing single-cell foundation models were trained mainly on observational atlases and, in the authors' account, earlier versions of their own architecture trained only on observational data did not do well on context-dependent tasks. Two things were missing: perturbation-rich pretraining data, which Tahoe-100M provides (over 100M cells, 50 cancer cell lines, more than 1,100 drug conditions), and an implementation efficient enough to scale model size at reasonable cost. The model is aimed at cancer-relevant readouts: gene essentiality, hallmark pathway structure, and perturbation responses in unseen cell contexts.

## 2. Core idea

The modelling recipe is deliberately conventional (scGPT's masked expression prediction) and the contribution lies in three places:

1. **Perturbation-rich data plus chemistry conditioning.** Pretraining includes Tahoe-100M, and for those cells a `<drug>` token carries the compound identity (377 drugs), initialized from 2,048-bit Morgan fingerprints and trained jointly, so cell and gene embeddings are learned with knowledge of the treatment.
2. **Engineering for scale.** scGPT's custom attention mask (masked tokens may attend only to themselves and unmasked tokens) forced two separate attention calls. The authors observe that the mask is redundant, because masked tokens already have their expression hidden. Removing it allows dense attention with FlashAttention throughout. Together with streaming data loading, BF16, low-precision LayerNorm and FSDP, this gives 3-30x better compute efficiency than SE-600M, scGPT, UCE and nv-Geneformer, and makes a 3B model affordable (MFU about 0.43).
3. **Embeddings as a backbone for other models.** Rather than building a perturbation head, the authors use Tx1 cell embeddings as the representation space for STATE's State Transition (ST) model, replacing STATE's own SE embedding.

## 3. Method

### 3.1 Overview

```text
 cell: sample S expressed genes  ->  [<cls>] [<drug>?] g1 ... gS [<pad>...]
   token = GeneEmb(g) + ExprMLP(bin(x)) + mask vector (if masked)
   <drug>: one-hot -> Morgan fingerprint (trainable) -> MLP
        |
   L x Pre-Norm Transformer (dense attention, FlashAttention)
        |
   gene-aware decoder:  token emb -> masked expression bin  (MSE)
   cell-aware decoder:  <cls> emb c  x  sigmoid(W_Q gene emb) -> masked bins (MSE)
   loss = gene loss + cell loss  (equal weight)

 downstream: frozen gene / cell embeddings -> random forest / MLP / classifiers
             frozen cell embeddings -> STATE's ST model -> perturbed embeddings
```

### 3.2 Tokens and expression binning

Genes are sampled randomly from the expressed set and padded to length S. Expression is binned per cell by quantiles, as in scGPT, but with left-sided bucketing plus an offset of 1, because scGPT's right-sided default inflates small counts into higher bins. Gene embeddings are learned from scratch; ESM-2 initialization was tried but not used in the final models. The vocabulary includes non-coding genes, unlike STATE's protein-coding-only vocabulary.

### 3.3 Two decoders

The gene-aware decoder predicts each masked bin from that token's contextual embedding. The cell-aware decoder predicts masked bins only from the `<cls>` embedding, through a bilinear score between the cell embedding and a gated query projection of each gene's representation. This second loss forces the cell embedding to summarize the whole cell. MSE regression on bin indices worked better than cross-entropy over bins, which ignores the ordering.

### 3.4 Training

Masking ratios of 15/30/50/75% were compared; 30% and 50% were best and 50% was used. Tx1-3B was trained in two stages: four epochs at sequence length 1,024 (LR 3e-4, cosine schedule), then one epoch at 2,048 on a stricter quality-filtered subset (at least 1,000 genes and 2,000 counts per cell) at a constant LR of 3e-5. The drug token was used only for Tx1-3B; the 70M and 1.3B models were trained without it and without scBaseCount.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Broad essentiality | DepMap 23Q4 + CCLE bulk RNA-seq; random forest on mean gene embeddings, 5-fold CV over genes | Tx1-3B has the highest mean AUROC and AUPRC; the authors describe Tx1 as the only foundation model matching or beating a linear baseline (values shown only in figures) |
| Context-specific essentiality | Same data, stratified by fraction of essential lines; random forest on contextual gene embeddings | Tx1-3B gives the best overall AUROC across strata |
| Hallmark membership | 50 MSigDB hallmark sets (4,384 genes), MLP on gene embeddings, 5 seeds | Mean AUPRC 0.31, ahead of SE-600M, TranscriptFormer (Metazoa) and nv-Geneformer-100M |
| Cell type classification | Tabula Sapiens 2.0, 5 tissues, czi-benchmarks | Comparable to or better than TranscriptFormer (multi-species) despite human-only training |
| Perturbation separability | kNN classifying treated vs control cells, Tahoe-100M and Parse-PBMC | Tx1 embeddings separate treated from control cells much better than HVG representations |
| Perturbation prediction | ST trained on Tahoe-100M with HVG, SE-600M or Tx1 representations; few-shot and zero-shot (held-out cell lines) splits; Pearson delta | Tx1+ST matches HVG-space ST and beats SE-600M+ST and the mean baselines |
| Cross-dataset transfer | ST adapted from Tahoe-100M to Parse-PBMC, four donors held out | Tx1 embeddings give the best performance |
| Scaling | 70M, 1.3B, 3B | Hallmark AUPRC and contextual essentiality AUROC increase monotonically with size; Tahoe-100M Pearson delta improves substantially from 70M to 3B |

The engineering result (removing the redundant attention mask, plus efficient data loading) is the most transferable lesson. The benchmark claims need caution: most numbers appear only in figures; downstream evaluations use frozen embeddings with shallow readouts, even though the abstract says "fine-tuned"; and for perturbation prediction Tx1 merely matches using the HVG expression space directly, so its advantage there is relative to SE-600M rather than to the raw data. The scaling comparison also confounds model size with data and recipe, since the smaller models were trained without scBaseCount and without the drug token.

## 5. Related work

- **[scGPT](scgpt.md)**: the architectural parent: gene + binned-expression tokens, masked expression prediction, a cell-embedding decoder. Tx1 changes the binning side, removes scGPT's attention mask, adds a drug token and scales up by about two orders of magnitude.
- **[STATE](state.md)**: the closest partner and competitor. Tx1 reuses STATE's ST module and benchmark splits and substitutes its own embeddings for SE-600M, reporting better perturbation transfer. Both models are pretrained on Tahoe-100M, scBaseCount and CELLxGENE.
- **[TranscriptFormer](transcriptformer.md)** and **nv-Geneformer**: the main foundation model baselines for gene-level tasks and cell-type classification.
- **[GeneJepa](genejepa.md)**: also pretrained on Tahoe-100M, but argues against the masked reconstruction objective that Tx1 keeps.

## 6. Limitations and open questions

- Acknowledged by the authors: Tahoe-100M covers in vitro cancer cell lines, not primary cells, tissue microenvironments or in vivo perturbations; no protein or spatial modalities.
- The drug token is used in pretraining, but the paper does not test whether it helps any downstream task, nor whether the model can be prompted with unseen drugs. Ablating it is confounded with model size.
- Most results are reported only as bar charts without numbers in the text, so the size of the gains over baselines is hard to judge from the paper alone.
- In the perturbation task, an HVG expression baseline already performs about as well as Tx1+ST, which raises the question of what the foundation model contributes beyond cross-dataset transfer (Parse-PBMC).
- How much of the gain over SE-600M comes from scale versus objective or data is not disentangled.
