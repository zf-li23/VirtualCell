---
node: GET
status: done
filled: 2026-12-14
---

# GET

> GET (general expression transformer) predicts cell-type-specific gene expression from chromatin accessibility plus motif content of ~200 consecutive accessible regions, pretrained by masking regions across 213 human cell types so that it generalises to cell types it never saw during expression fine-tuning.

| At a glance | |
|---|---|
| Architecture | Transformer encoder (12 layers, 768-d) over regulatory elements, with a linear region-embedding layer and swappable output heads |
| Input | 200 accessible regions × (282 motif-cluster binding scores + 1 accessibility score), covering roughly 2–4 Mbp |
| Objective | Pretraining: masked-region reconstruction of motif (and optionally accessibility) scores, mask ratio 0.5. Fine-tuning: Poisson NLL on strand-specific expression per region |
| Parameters | not reported |
| Training data | Pseudobulk scATAC-seq from 213 fetal and adult cell types (about 1.3 million nuclei); 153 of them have paired expression for fine-tuning |

## 1. Problem and motivation

Sequence-to-expression models such as ExPecto, Basenji2 and Enformer learn from fixed sets of training tracks and can only predict well for cell types they were trained on. Single-cell foundation models (Geneformer, scGPT, scFoundation) encode transcriptomes but say nothing about how expression arises from the chromatin landscape. The authors wanted one model that learns a general "regulatory grammar" (how TF binding sites and accessible elements combine) and transfers to unseen cell types, new platforms and new assays, while staying interpretable enough to extract regulatory elements and TF–TF interactions.

## 2. Core idea

Two choices carry the design:

- **Regions as tokens, motifs as features.** Instead of modelling raw DNA at base resolution, each accessible region is summarised as a vector of motif-cluster binding scores multiplied in (or concatenated with) its accessibility in a given cell type. A window of 200 consecutive peaks approximates the "receptive field" of RNA polymerase II. Sequence fixes what a region can bind; accessibility makes it cell-type-specific. Because the same motif biochemistry holds across cell types, a model trained on many chromatin contexts can extrapolate to a new one.
- **Two-stage training that decouples accessibility from expression.** Pretraining (p) uses only accessibility data, which is far more plentiful than paired multiome data, and asks the model to fill in masked regions. Fine-tuning (f·p) adds an expression head on paired data. Ablation shows the pretraining stage is what makes leave-out-cell-type prediction work.

## 3. Method

### 3.1 Overview

```text
scATAC-seq atlas ──pseudobulk per cell type (>600 cells)──> peaks + logCPM accessibility
hg38 sequence ──scan 2,179 PWMs, collapse to 282 motif clusters──> motif scores per peak

200 consecutive peaks × [282 motif scores | accessibility]   (200 × 283 matrix)
        │
   RegionEmb (linear → 768-d per region)
        │
   12 × Transformer encoder (region-wise multi-head attention)
        │
   ├─ pretraining head: reconstruct masked regions' motif/accessibility scores
   └─ fine-tuning head: expression on + and − strand per region (200 × 2)
        │
   interpretation: Jacobian / contribution scores → region importance, motif importance
```

### 3.2 Input features

- Motif features: 2,179 position weight matrices from the Vierstra motif clustering are grouped into 282 clusters. Within a cluster, overlapping matches are reduced to the best one, then summed per region and min–max normalised across regions.
- Accessibility: logCPM of fragments in each peak for a pseudobulk. A "binary ATAC" variant sets accessibility to 1 for every called peak and was used for most regulatory analyses.
- Expression labels: log10(TPM+1) assigned to a region if it overlaps a gene's TSS (summed over multiple genes), 0 otherwise. Non-promoter regions therefore act as negative labels. Where accessibility and expression were measured separately, they were matched by cell-type annotation (fetal expression atlas, Tabula Sapiens).

### 3.3 Training

- Pretraining: 50% of regions are replaced by a shared learnable [MASK] token, in the style of masked autoencoders, and the model reconstructs their features. AdamW, batch size 256, 800 epochs, about a week on 16 V100s.
- Fine-tuning: same backbone, new linear head, Poisson negative log-likelihood (as in Enformer), 100 epochs on 8 A100s. Sliding windows with stride 100 peaks.
- LoRA on the embedding and encoder layers is offered for adapting to a new assay or platform.

### 3.4 Interpretation

Gradients of predicted expression with respect to the input give region-level and motif-level contribution scores for each gene. Stacking motif contributions across genes yields a gene × motif matrix. Running LiNGAM causal discovery on this matrix gives a directed motif–motif interaction network, which the authors then screen for structural interactions with AlphaFold2/3 to build the GET Catalog of TF interactions.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Expression in an unseen cell type | Leave out fetal astrocytes, genes with accessible promoters | Pearson r = 0.94 (R² = 0.88). Baselines: TSS accessibility r = 0.47, gene activity score r = 0.51, top-correlated training cell type r = 0.83, training mean r = 0.78 |
| Pretraining ablation | Same leave-out setting, fine-tuning only | Pearson drops to about 0.6 |
| Fetal → adult transfer | Train on fetal only | Mean R² 0.53 across adult cell types vs 0.33 using matched fetal cell types |
| Zero-shot lentiMPRA | K562, model fine-tuned on K562 OmniATAC + NEAT-seq, never saw MPRA data | Pearson r = 0.45 (0.55 when combined with K562 accessibility) vs Enformer r = 0.44 on a 2,000-element subset; Enformer is better on enhancer and repressed elements. GET screened all 226,243 elements in the time Enformer needed for 2,000 |
| Enhancer–gene pairs | HbF loci in fetal erythroblasts (HbFBase), K562 CRISPRi (ENCODE) | Higher AUPRC than Enformer, HyenaDNA, DeepSEA and ABC, especially for distal (>100 kb) pairs |
| TF–TF interaction recovery | Top 1% of 79,242 motif pairs vs STRING | Precision 25.2% (causal) and 15.9% (correlation) vs 5.6% random |
| Case study | PAX5 in B cells | Predicted PAX5 IDR – NR/3 interaction; proximity labelling confirmed PAX5–NR2C2, and the leukaemia germline variant G183S increased it |

The headline is generalisation: a model that sees only motifs and accessibility predicts expression in a held-out cell type about as well as biological replicates correlate (the paper quotes r = 0.92–0.99 for astrocyte replicates). Caveats: the leave-out evaluation is shown in detail for astrocytes and summarised for other fetal cell types in extended data. Expression labels for most cell types come from unpaired atlases matched by annotation. The STRING-based benchmark is limited by how incomplete annotated TF–TF interactions are.

## 5. Related work

- **[Enformer](https://doi.org/10.1038/s41592-021-01252-x)**: the main baseline and architectural reference. Enformer works from raw sequence and is tied to its training tracks. GET replaces base-level sequence with region × motif tokens plus accessibility, borrows its Poisson loss, and adds masked pretraining to generalise across cell types.
- **[Geneformer](geneformer.md), [scGPT](scgpt.md), [scFoundation](scfoundation.md)**: transcriptome foundation models cited as motivation. GET carries the pretrain-then-fine-tune recipe over to chromatin, but its tokens are genomic regions rather than genes.
- **[EpiAgent](epiagent.md), [ChromFound](chromfound.md), [Atacformer](atacformer.md)**: later scATAC-seq foundation models that work at single-cell resolution and target cell-level tasks (annotation, integration). GET works on pseudobulk cell types and targets regulation-level tasks (expression, CREs, TF interactions).

## 6. Limitations and open questions

- The authors list several limitations: GET relies mainly on accessibility, cannot separate TF homologues with near-identical motifs, and is trained on coarse cell states with region-level (not nucleotide-level) sequence features.
- It works on pseudobulk, not single cells, and needs roughly 600+ cells per type. It is not a single-cell embedding model in the usual sense.
- No disease or perturbed states are in pretraining. Non-coding variant effects are proposed as future work and not evaluated, since motif aggregation per region is coarse for single-nucleotide changes.
- The window is a fixed 200 peaks, so its genomic span varies with peak density across cell types and loci. How sensitive results are to this choice is only briefly discussed.
- The full causal-network and structural catalogue analyses sit largely in the supplementary material. I did not verify them beyond the main-text summaries.
