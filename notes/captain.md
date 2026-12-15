---
node: CAPTAIN
status: done
filled: 2026-12-14
---

# CAPTAIN

> CAPTAIN is an RNA + surface-protein foundation model pretrained on 4.2 million CITE-seq-type cells. An scGPT-initialised RNA encoder enriched with gene prior knowledge feeds, through cross-attention, a protein encoder over a harmonised vocabulary of 382 surface proteins. The joint embedding supports protein imputation and expansion, annotation, integration and protein-aware cell–cell communication.

| At a glance | |
|---|---|
| Architecture | Dual-encoder Transformer. RNA encoder: masked-attention Transformer from scGPT, initialised with its 33M-cell weights. Protein encoder: standard Transformer encoder with a cross-attention block that attends to RNA embeddings. MLP heads on a fused joint embedding |
| Input | RNA: species token, gene tokens + per-cell binned expression, gene embeddings enriched with four prior-knowledge embeddings (GRN, promoter DNABERT, gene family, co-expression). Protein: tokens from the fixed 382-protein surface vocabulary |
| Objective | Multi-task: masked gene expression prediction (MSE), protein abundance prediction from the joint embedding (MSE over the proteins measured in each cell's panel), and quantile (pinball) loss for protein prediction intervals |
| Parameters | not reported (RNA encoder initialised from scGPT) |
| Training data | scT&P-4M: over 4.2 million human and mouse cells with paired RNA and surface proteins, 249 samples, 13+ tissues, 11 disease types, 92% CITE-seq. Panels per dataset range from 2 to 210 proteins (mean 78) |

## 1. Problem and motivation

Single-cell foundation models are trained on transcriptomes alone, yet surface proteins are the phenotypic determinants in immunology and development and correlate imperfectly with RNA. CITE-seq panels are small and differ between studies (tens to a few hundred antibodies), with inconsistent naming and strong batch effects, so joint modelling across studies is hard. The authors set out to make surface proteins "first-class" in a pretrained representation rather than a downstream prediction target, by harmonising a large corpus of co-assayed data.

## 2. Core idea

- **A harmonised protein vocabulary.** By resolving antibody naming across 249 samples, the authors define one set of 382 surface proteins, including proteins not mapped to a single gene. Every dataset becomes a partially observed vector over this vocabulary. Losses are computed only on the measured proteins, so heterogeneous panels can be pooled and the model can predict the whole vocabulary, about 4.9 times a typical panel.
- **Protein-aware pretraining on top of an RNA foundation model.** The RNA side reuses scGPT (architecture and weights) plus GeneCompass-style prior-knowledge gene embeddings. The protein encoder learns to read protein tokens conditioned on the RNA context through cross-attention, so the joint embedding aligns transcriptomic state with protein phenotype.

## 3. Method

### 3.1 Overview

```text
RNA: [species] + gene tokens + binned values
     gene emb = token emb ⊕ prior knowledge (GRN, promoter-DNABERT, gene family, co-expression)
        │
RNA encoder (scGPT masked-attention Transformer, scGPT-initialised)
        │ RNA embeddings ───────────────────────┐
        ▼                                         ▼
masked gene expression head (MSE)       protein encoder: self-attention over the
                                        382 protein tokens + cross-attention to RNA
                                                  │
                                       joint embedding z ─> MLP: protein abundance (MSE on measured proteins)
                                                         └> quantile heads (pinball loss, prediction intervals)
downstream: protein imputation (fine-tuned) / expansion (zero-shot, within the 382 vocabulary),
            annotation, batch & multi-omic integration, ligand(RNA)–receptor(predicted protein) communication
```

### 3.2 Inputs and normalisation

RNA uses scGPT's per-cell value binning, preceded by log1p and HVG selection at fine-tuning. Genes missing from the prior-knowledge vocabulary get zero prior vectors. Protein values are normalised per cell (divided by total protein, scaled by the dataset median, natural log), following sciPENN-style preprocessing, to reduce batch effects across tissues and studies.

### 3.3 Protein-informed cell–cell communication

Ligand levels come from RNA, and receptor levels come from CAPTAIN-predicted proteins. Significance is assessed by permutation. This lets receptor abundance enter communication inference even when the receptor is not on the antibody panel or is decoupled from its mRNA.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Protein imputation / expansion | 4 CITE-seq sets: human PBMC (198 proteins), MALT (10), monocytes (10), mouse PBMC (80); vs Seurat, sciPENN, totalVI, scTranslator, scTEL | Fine-tuned CAPTAIN is best on PCC/RMSE. Wilcoxon p vs second best: 3.35e-26, 7.81e-3, 5.46e-2, 1.17e-13. Zero-shot is competitive with reference-based Seurat. On mouse PBMC only CAPTAIN covers the full 80-protein panel (scTEL 19 proteins, scTranslator 1 overlapping) |
| Cell type annotation | Human PBMC CITE-seq; 5 scRNA-seq + 5 CITE-seq cohorts with 5-fold CV | 96.1% accuracy on PBMC. Best mean metrics across cohorts vs scGPT, Seurat and others |
| Fine-grained T-cell subtypes | BMMC CITE-seq, 13 T-cell subtypes | Macro-F1 0.73 vs Seurat 0.61 and scGPT 0.04 (scGPT labels all as CD4+ naive) |
| Batch integration | 3 multi-batch scRNA-seq sets; multi-omic sets (COVID-19 CITE-seq; CITE/ECCITE/TEA-seq, over 60,000 cells); vs Seurat, Harmony, scANVI, scVI, Scanorama, scGPT, MOFA2, totalVI, bindSC | Among the top performers. Highest AvgBIO on PBMC healthy (ARI about 0.216 above scVI/scANVI). Cross-platform integration is hard for all methods (low iLISI/kBET) |
| Cell–cell communication | CITE-seq PBMC, CD4+ naive T → NK; vs NATMI, Connectome, CellChat, CellPhoneDB, SingleCellSignalR | 22 interactions prioritised, 18 (81.8%) literature-supported, vs 6 for the strongest alternative. Strong-signal receivers upregulate NicheNet targets |
| COVID-19 case | Multi-sample severity series | Rising platelet → monocyte signalling with severity. Proposes a S100A9–CD36 axis, supported by docking (a hypothesis, not validated) |

The lasting contribution is mostly data-centric, as the authors themselves say: a harmonised 4.2M-cell RNA+protein corpus with a fixed 382-protein vocabulary, and a protein-aware joint embedding on top of scGPT. Caveats: zero-shot prediction only covers that fixed vocabulary. Performance is weaker for rarely measured proteins, and evaluation for those is optimistic because they are tested only where they are measured. Several baselines (scTranslator, scTEL) barely overlap the evaluation panels, so the comparisons there are uninformative. The communication results rely on literature curation and are hypotheses.

## 5. Related work

- **[scGPT](scgpt.md)**: the RNA encoder's architecture, value binning and initial weights come directly from scGPT. CAPTAIN adds a protein encoder and prior-knowledge embeddings.
- **[GeneCompass](genecompass.md)**: the source of the prior-knowledge gene embeddings (GRN, promoter, gene family, co-expression).
- **[scTranslator](sctranslator.md)**: a pretrained RNA→protein translator and baseline. scTranslator decodes arbitrary protein IDs from bulk-plus-single-cell pretraining. CAPTAIN fixes a curated surface-protein vocabulary and learns a joint representation from 4.2M real co-assayed cells.
- **[scLinguist](sclinguist.md)**: a contemporaneous RNA→protein foundation model that pretrains each modality on unpaired data. CAPTAIN instead pretrains only on paired data, with the RNA side borrowed from scGPT.
- **[totalVI](https://doi.org/10.1038/s41592-020-01050-x) / [sciPENN](https://doi.org/10.1038/s42256-022-00545-w) / [Seurat v4](https://doi.org/10.1016/j.cell.2021.04.048)**: per-dataset or reference-based protein imputation baselines. CAPTAIN borrows sciPENN's protein normalisation.

## 6. Limitations and open questions

- Zero-shot protein prediction is bounded by the 382-protein vocabulary and by which tissues and proteins the corpus covers. The authors explicitly caution about long-tail proteins and under-represented tissues, since the corpus is heavily immune.
- The authors say the contribution is system-level integration rather than architectural novelty. How much of the gain comes from scGPT initialisation versus protein-aware pretraining is not isolated in the main text.
- Communication inference uses static ligand–receptor databases with no spatial constraints, so predictions indicate interaction propensity, not contact.
- Several key numbers (per-dataset annotation and integration metrics) are in supplementary data I did not read.
- I could not determine model size (layers, dimensions) from the main text.
