---
node: scLinguist
status: done
filled: 2026-12-14
---

# scLinguist

> scLinguist borrows the recipe of multilingual machine translation for RNA-to-protein prediction. It pretrains RNA and protein encoder–decoders separately on large unpaired single-cell corpora, then joins the RNA encoder to the protein decoder with an MLP adapter and post-trains on a smaller paired set, so it can predict thousands of proteins from scRNA-seq zero-shot or after fine-tuning.

| At a glance | |
|---|---|
| Architecture | Encoder–decoder with Hyena blocks (gated long convolutions + FFN) in both RNA and protein encoders/decoders; MLP cross-modal adapter; non-autoregressive, single-pass output |
| Input | Continuous normalised expression of 19,202 protein-coding genes, each feature a token embedded by a per-feature linear projection (no binning or ranking) |
| Objective | Stage 1: denoising autoencoding per modality (RNA masks 60% of non-zeros plus an equal number of zeros; protein masks 40% at random). Stage 2: MSE between predicted and measured protein |
| Parameters | not reported |
| Training data | 15M scRNA-seq profiles (CELLxGENE), 13M single-cell protein profiles (SPDB, antibody and mass-spec based), 3M paired RNA–protein profiles (SPDB). Outputs up to 6,247 proteins |

## 1. Problem and motivation

RNA is a poor proxy for protein, yet single-cell proteomics is limited (antibody panels of under about 200 proteins, or noisy, insensitive mass spec) and paired RNA–protein assays (CITE-seq, AbSeq) are costly and rare. Existing predictors (totalVI, scArches, scButterfly) are not foundation models, need lots of paired data and generalise poorly. scTranslator pretrains on bulk paired data, which the authors argue lacks single-cell resolution and ignores the large unpaired single-cell corpora. scLinguist aims to make the best use of abundant unimodal data and scarce paired data.

## 2. Core idea

- **Monolingual pretraining, bilingual post-training.** As with mBART-style translation models, each "language" (RNA, protein) first learns its own grammar from unpaired data through masked denoising. Only a lightweight adapter plus continued training on paired data is needed to translate. This decouples representation learning from the scarce paired data.
- **Continuous values and Hyena.** Expression enters as continuous values through per-feature linear embeddings (no bins), and Hyena's long convolutions handle about 19k gene tokens efficiently. Output is a single forward pass over all proteins, not autoregressive decoding.
- **Balanced masking for sparse RNA**, so the denoiser cannot win by predicting zeros.

## 3. Method

### 3.1 Overview

```text
Stage 1 (unpaired):
  RNA (19,202 genes, continuous) ─mask 60% nonzero + equal zeros─> RNA encoder ─> RNA decoder ─> reconstruct
  protein (SPDB)                 ─mask 40%─────────────────────> protein encoder ─> protein decoder ─> reconstruct
        (all encoders/decoders: stacked Hyena blocks; per-feature linear value embedding)

Stage 2 (paired, 3M cells):
  RNA ─> RNA encoder ─> MLP adapter ─> protein decoder ─> protein abundances  (MSE)
        (encoder + decoder post-trained, adapter learned)

Stage 3: zero-shot inference, or fine-tuning on a target paired dataset
         readouts: predicted proteome for clustering/annotation;
                   pseudo-perturbation by zeroing an input gene
```

### 3.2 Pretraining details

RNA is QC-filtered (for example, at least 250 detected genes), normalised, restricted to human protein-coding genes (19,202, with missing genes filled), then masked with the balanced scheme (60% of non-zero entries and an equal number of zeros per cell). Protein data are denser, so 40% of measured values are masked uniformly. Encoders and decoders share structure across modalities but keep separate parameters.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Protein prediction, unseen cell types | Setting 1, BM and BMMC; vs totalVI, scArches, scButterfly (and input-matched scButterfly_R), scTranslator | Best PCC, MSE and MMD. Against the strongest competitor, MSE down 33.28% on average, PCC up 8.82%, MMD down 26.73% |
| Protein prediction, random split | Setting 2a | Still best: MSE down 11.87%, PCC up 1.05%, MMD down 4.97% vs next best |
| Unseen proteins | Setting 2b, 8 proteins withheld on BMMC (only pretrained models can do this) | Better than scTranslator on all metrics |
| Few-shot / zero-shot | 20 training cells (PBMC, CBMC); zero-shot on unseen data | Better than scTranslator in both. Zero-shot improves with more pretraining data |
| Heterogeneity and batch effects | Predicted proteins on BM and BMMC, scIB-style metrics | Aggregate score 0.72, above even the measured proteins (0.70). Annotation F1 median close to 0.9 vs 0.6–0.7 for most baselines |
| Real perturbations | Papalexi ECCITE-seq, trained on controls only, 11 knockouts | Best mean-wise PCC and PCC_delta. Best classification of CD274 vs CD86 perturbation groups |
| Transfer across health states | Healthy heart → heart failure with 20-cell few-shot | Best MSE/PCC, ARI/NMI and PCC_delta of disease shifts |
| Spatial transfer | Tonsil spatial RNA+protein, one slice fine-tunes, one tests | Best MMD and MSE. Moran's I correlation 0.64 (scButterfly_R 0.62, scTranslator negative) |

The design lesson is to pretrain each modality on unpaired data and use paired data only to learn the bridge. This beats bulk-pretrained scTranslator most clearly in zero-shot, few-shot and spatial transfer, where single-cell-level priors matter. Caveats: baselines are mostly per-dataset models plus one pretrained competitor. Several metrics are reported only as relative improvements. Predicted proteins scoring higher than measured proteins on clustering metrics may partly reflect denoising or smoothing rather than fidelity. The pseudo-perturbation (CD28 knockout) evidence is qualitative, based on a STRING overlap.

## 5. Related work

- **[scTranslator](sctranslator.md)**: the direct predecessor and main pretrained baseline. Both cast RNA→protein as translation with an encoder–decoder. scTranslator pretrains on bulk paired data, while scLinguist pretrains each modality on unpaired single-cell data and post-trains on single-cell pairs.
- **[CLM-X](clm-x.md)**: a parallel strategy for RNA + ATAC. It also exploits large unimodal corpora before paired training, but uses a shared-attention multiway Transformer and masked reconstruction rather than separate encoder–decoders with an adapter.
- **[scGPT](scgpt.md), [scFoundation](scfoundation.md)**: transcriptome-only foundation models cited as motivation. scLinguist's RNA pretraining with balanced zero/non-zero masking and continuous values is close to scFoundation's.
- **[totalVI](https://doi.org/10.1038/s41592-020-01050-x) / [scArches](https://doi.org/10.1038/s41587-021-01001-7) / [scButterfly](https://doi.org/10.1038/s41467-024-47418-x)**: per-dataset RNA–protein models used as baselines.

## 6. Limitations and open questions

- The paper validates only RNA→protein. Other modality pairs are claimed to be possible but not shown.
- Most downstream datasets are immune (PBMC, BM, BMMC, CBMC) with antibody panels of tens to a few hundred proteins. Accuracy for the bulk of the 6,247 predictable proteins, many seen only in mass-spec data, is not directly evaluated.
- Model size (number of Hyena blocks, hidden size) and compute were not given in the parts I read.
- How antibody-based and mass-spec protein measurements, which have very different scales and noise, are harmonised in the 13M-cell protein corpus is not clear from the main text.
- Benchmarks are run by the authors with standardised inputs. Fairness to scTranslator, whose input format was matched, and to the per-dataset VAEs is hard to judge without the supplement.
