---
node: HoloCell
status: done
filled: 2026-12-14
---

# HoloCell

> HoloCell is an 860M-parameter bidirectional Transformer pretrained on about 468 million human single-cell profiles spanning chromatin accessibility, RNA and protein, plus paired ATAC–RNA and RNA–protein cells. Every element (cCRE, gene or protein) is written as a gene-anchored token triplet, so all three omic layers share one vocabulary. Diffusion-style masked decoding then lets the same model generate RNA from ATAC and protein from RNA without any task-specific head.

| At a glance | |
|---|---|
| Architecture | 24-layer bidirectional pre-norm Transformer encoder, hidden size 1280, 20 heads, SwiGLU FFN (5120), RMSNorm, rotary positions, FlashAttention-2. Three summed input embeddings (identity 1, identity 2, value) and three per-position output heads |
| Input | Per cell, non-zero elements sorted by processed signal and capped at 8192 (ATAC), 4096 (RNA) or 1024 (protein). Each element is a triplet: anchor gene; modality token, or for a cCRE its distance rank to the anchor gene; value binned into 512 levels. Paired cells are concatenated as `[CLS] ATAC [SEP] RNA [SEP] protein [SEP]` |
| Objective | Dynamic span masking (ratio drawn from U(0,1), spans of 1–16, cross-entropy on all three token fields) + CLS signal reconstruction (BCE for ATAC, MSE for RNA/protein) + cell–element alignment. A post-training stage adds cross-modal generation with an imputation transition token |
| Parameters | 860M+ |
| Training data | HMOC-468M: 67.9M RNA, 11.4M ATAC (over 1.35M cCREs), 383.5M protein (mostly CyTOF), 2.4M paired ATAC–RNA, 2.9M paired RNA–protein cells; over 425B tokens |

## 1. Problem and motivation

Most single-cell foundation models cover one modality, usually RNA, sometimes ATAC or protein. Yet chromatin accessibility, transcription and protein abundance are coupled views of the same cell state along the central dogma. Bringing them into one model faces two obstacles. First, the feature spaces are very different: about 1.35 million cCREs against about 19k genes and a few dozen to a few hundred proteins, so a flat vocabulary is huge and shares no structure across layers. Second, the generative models that do exist borrow left-to-right autoregression from language models (scMulan, TranscriptFormer) or encode cCRE coordinates as digit strings (Cisformer), although a cell profile is an unordered set. HoloCell aims at one encoder that represents, integrates and translates all three layers.

## 2. Core idea

- **One coordinate system anchored on genes.** A cCRE is named by the gene it is near and its distance rank to that gene. A transcript is the gene itself. A protein is the gene that encodes it. All three map into the same triplet format, so the vocabulary stays small, cross-modal parameters are shared, and every token is readable in gene terms.
- **Masked diffusion instead of autoregression.** Pretraining uses masking ratios drawn from U(0,1) over contiguous spans, which is exactly the training a masked-diffusion language model (LLaDA-style) needs. At inference the target modality starts fully masked and is filled in by confidence over several rounds, with no arbitrary token order.
- **Unimodal data for breadth, paired data for links.** Hundreds of millions of single-modality cells give coverage. About 5 million paired cells teach the cross-modal correspondences used later for integration, label transfer and conditional generation.

## 3. Method

### 3.1 Overview

```text
cell profile (ATAC / RNA / protein, or paired)
   │  TF-IDF + log1p (RNA, ATAC); arcsinh/5 (CyTOF); modified CLR (CITE-seq ADT)
   │  keep non-zero elements, sort by signal, cap length (8192 / 4096 / 1024)
   ▼
triplet tokens per element
   gene   : (Gene_i,   <SPC_G>,          BIN(G_i))
   cCRE   : (Gene_i,   rank j to Gene_i, BIN(C_ij))
   protein: (Gene_i,   <SPC_P>,          BIN(P_i))      BIN = 512 levels
   paired : [CLS] T(A) [SEP] T(R) [SEP] T(P) [SEP]
   ▼
emb(id1) + emb(id2) + emb(value) → RMSNorm → 24-layer bidirectional Transformer (d=1280)
   │
   ├─ masked positions → 3 linear heads (id1, id2, 512-bin value), cross-entropy
   ├─ h_CLS → per-modality MLP decoder → reconstruct whole profile (BCE ATAC / MSE RNA, protein)
   └─ h_i  → MLP g → per-element score (accessible? / value)          [cell–element alignment]

post-training: [CLS] S(source) <IMP_s2t> masked S(target) → loss on masked target positions
inference:     target all [MASK] → predict → unmask most confident → repeat until none left
```

### 3.2 Gene-anchored hierarchical tokenization

Each cCRE is assigned to a gene and ranked by genomic distance to it ("the j-th closest regulatory element of gene i"). The first token is therefore always a gene identity. The second token separates modalities: a special RNA or protein token, or the cCRE's rank. The third token is the binned value. This replaces a 1.35M-entry cCRE vocabulary with a gene vocabulary plus a rank vocabulary. The reference cCRE set is taken from an earlier single-cell epigenomics foundation model. Elements are ordered by descending signal, which matters only for truncation, because rotary positions are applied but the model is trained and decoded as on a set.

### 3.3 Pretraining objectives

1. **Dynamic masked prediction.** The masking ratio is sampled from U(0,1) and masked positions form spans of 1–16 tokens. A masked position hides the whole triplet, and three heads recover gene identity, modality/rank, and value bin.
2. **Signal reconstruction.** An MLP decoder per modality reconstructs the entire profile from the CLS state (BCE for accessibility, MSE for expression and protein). This pushes global information into CLS, which serves as the cell embedding.
3. **Cell–element alignment.** An MLP on each element's hidden state predicts whether that cCRE is accessible (BCE) or its expression/abundance (MSE). The paper calls this contrastive learning, but as written it is a per-element regression/classification.

The three losses are summed with weights. Pretraining is staged over unimodal and paired data; the methods excerpt I read does not give the stage schedule or the loss weights.

### 3.4 Cross-modal generation

Post-training conditions on a source modality followed by a task token `<IMP_s2t>` and a dynamically masked target. Loss is computed only on masked target positions. The paper trains ATAC→RNA and RNA→protein. At inference all target positions start masked. Each round fills a subset of the most confident positions according to an unmasking schedule, until nothing is masked. Chaining the two directions gives ATAC→RNA→protein.

### 3.5 Adaptation for integration

- **Representation fine-tuning:** reconstruction loss only, lr 5e-5, 3 epochs, batch 64 (1024 for protein). The CLS state is used as the embedding.
- **Paired alignment:** each modality is encoded separately, with a symmetric CLIP-style InfoNCE loss; true pairs are positives and other cells in the batch are negatives.
- **Unpaired ATAC–RNA:** zero-shot embeddings are matched by entropy-regularised optimal transport on cosine cost. An ATAC cell is kept if its maximum assignment probability is at least 10/n_RNA, and its best unused RNA cell becomes its pseudo-pair. The pseudo-pairs then go through contrastive fine-tuning.

## 4. Results

Clustering uses Leiden with resolution searched so the cluster count matches the label count. Metrics are ARI/NMI.

| Task | Setting | Main result |
|---|---|---|
| RNA representation | HDMA fetal atlas (817,740 cells, 134 types); vs scGPT, scFoundation, scVI | Zero-shot +18.2% ARI, +5.3% NMI over the best baseline; fine-tuned +22.9% ARI, +9.5% NMI |
| ATAC representation | HDMA; vs EpiAgent, scBasset, CASTLE | Zero-shot +8.7% ARI, NMI comparable; fine-tuned +13.0% ARI, +9.5% NMI |
| Protein representation | Kotliarov2020 CyTOF; vs cyCombine, cytoVI, FlowSOM | Zero-shot comparable; better after fine-tuning. 4 RNA, 5 ATAC and 3 protein extra test sets: mostly above baselines |
| Paired ATAC–RNA | HSC (Ma2020) | RNA only 0.746/0.767, ATAC only 0.460/0.524, paired zero-shot 0.855/0.830, fine-tuned 0.875/0.847 |
| Paired ATAC–RNA | PBMC 10x Multiome; vs MOJITOO | Zero-shot 0.752/0.811 (+24.6% ARI over MOJITOO); fine-tuned 0.763/0.843 |
| Paired RNA–protein | Kotliarov; Sacco2022 | Kotliarov zero-shot 0.862/0.887 (RNA only 0.751/0.809, protein only 0.863/0.889; +7.9% ARI over MOJITOO). Sacco zero-shot 0.602/0.758 vs MOJITOO 0.582/0.740; fine-tuned 0.665/0.766 |
| Tri-omics | TEA-seq, zero-shot, no tri-omic pretraining | 0.625/0.702 |
| Unpaired ATAC–RNA | CLIP adaptation vs SCARF; OT pseudo-pairs vs scGLUE, uniPort | Beats SCARF on label-transfer accuracy and F1, and on FOSCTTM in most sets. Brain 10x Multiome RNA→ATAC transfer accuracy 97%; CIMA zero-shot 0.568. With OT: similar to scGLUE on Brain, better ARI/NMI/matching on CIMA, scGLUE slightly higher iLISI |
| ATAC→RNA generation | PBMC 10x Multiome, zero-shot; vs EpiScanpy gene activity | Pearson on mean expression of top 3,000 HVGs: 0.798 vs 0.190. Per-cell-type Pearson mostly 0.7–1.0 vs 0.1–0.3; RMSE about 0.9–1.2 vs 1.6–2.0. More of the top-100 DEGs recovered |
| RNA→protein generation | Sacco2022, zero-shot; vs scTranslator | Pearson 0.948 vs 0.392 (both scaled to 0–1). Per-cell-type Pearson mostly 0.8–1.0 vs 0.2–0.5. Leiden on generated protein 0.533/0.644 vs scTranslator 0.287/0.461 (real protein 0.585/0.749) |
| Sequential generation | TEA-seq, ATAC→RNA→protein | Stage 1 per-cell-type Pearson mostly 0.7–0.9. Stage 2 more variable (error propagation); major marker-protein patterns kept |

Caveats. Most comparisons are relative percentages over the best baseline, read from figures. The ATAC→RNA baseline is a heuristic gene-activity score rather than a learned translator, so the size of the gap overstates the advantage over trained methods. The RNA→protein comparison rescales HoloCell outputs to scTranslator's range. Generation is judged on means, correlations and marker overlap, not on whether regulatory relationships are preserved.

## 5. Related work

- **[EpiAgent](epiagent.md)**: a single-cell ATAC foundation model and an ATAC baseline here. HoloCell's reference cCRE set comes from an earlier epigenomics foundation model, probably this one.
- **[SCARF](scarf.md)**: an RNA+ATAC foundation model and the unpaired-alignment baseline. HoloCell adds protein and generation.
- **[scTranslator](sctranslator.md)**: a dedicated RNA→protein translator and the baseline for HoloCell's RNA→protein generation.
- **[scGPT](scgpt.md) / [scFoundation](scfoundation.md)**: RNA-only foundation models and RNA baselines. HoloCell's value binning follows the same line.
- **[scMulan](scmulan.md) / [TranscriptFormer](transcriptformer.md)**: autoregressive single-cell generative models, the contrast for HoloCell's order-free masked-diffusion decoding.
- **[CAPTAIN](captain.md)**: another RNA+protein foundation model. CAPTAIN relies on paired CITE-seq only; HoloCell also uses huge unpaired CyTOF and ATAC corpora.

## 6. Limitations and open questions

- The authors note training is mainly on human data. Behaviour on other species, rare perturbation states and poorly sampled tissues is untested.
- Cross-modal ability rests on about 5M paired cells. The authors expect degradation on cell states missing from the paired corpus.
- Assigning each cCRE to a single gene by distance rank is compact but simplifies distal enhancers, 3D contacts and context-specific wiring (as the authors acknowledge). How a cCRE is assigned when it is near several genes is not stated in the methods I read.
- 383.5M of the 468M profiles are protein, mostly CyTOF with small panels, so the headline corpus size overstates the information content. The paper does not show how much each data source contributes.
- The pretraining stage schedule, loss weights, unmasking schedule and number of decoding rounds are not given in the main text. No ablation separates the effect of tokenization, objectives or paired data.
- The "cell–element alignment" objective is described as contrastive, but its formula is a per-element score with BCE/MSE. I could not tell from the text whether negatives are involved.
- Generation is evaluated with distributional and marker metrics only. The authors themselves call for causal or perturbational validation.
