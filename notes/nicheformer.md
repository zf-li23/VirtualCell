---
node: Nicheformer
status: done
filled: 2026-12-14
---

# Nicheformer

> A Geneformer-style rank-token transformer pretrained jointly on dissociated scRNA-seq and image-based spatial transcriptomics, so that a cell's expression alone carries enough information to predict its spatial niche, region and neighbourhood, even for dissociated cells.

| At a glance | |
|---|---|
| Architecture | Transformer encoder, 12 layers, 16 heads, d = 512, FFN 1,024 |
| Input | Genes ranked by expression relative to a technology-specific non-zero mean, prefixed by assay, modality and organism tokens; 1,500-token context |
| Objective | BERT-style masked token prediction (15% of gene and context tokens) |
| Parameters | 49.3M |
| Training data | SpatialCorpus-110M: 57.06M dissociated + 53.83M spatial cells (MERFISH, Xenium, CosMx, ISS), human and mouse, 73 tissues |

## 1. Problem and motivation

Single-cell foundation models such as Geneformer, scGPT and UCE are trained on dissociated data, which has lost the tissue context. The only earlier model that saw spatial data, CellPLM, used about 2M spatial cells and was not evaluated on spatial tasks beyond gene imputation. The authors argue that image-based spatial transcriptomics is now large enough to learn a representation in which spatial context is encoded, and that such a representation can then push spatial information back onto the much larger body of scRNA-seq data.

A second goal is a benchmark: existing evaluations (cell-type annotation, integration, GRN inference) do not test spatial awareness, so the paper defines new tasks — niche and region label prediction, neighbourhood composition and neighbourhood density regression.

## 2. Core idea

Keep the cell-level tokenisation of Geneformer, but train on a corpus where half the cells are spatial, and let the model know which technology and species each cell came from. Spatial coordinates are deliberately *not* used during pretraining: the bet is that a cell's transcriptome already reflects its microenvironment (through signalling and interactions), so a model that has seen many spatially profiled cells will learn features that are predictive of position. Spatial supervision only enters downstream, through a linear head or fine-tuning on labels derived from coordinates.

Two details make the joint training work. Expression is normalised by a separate non-zero mean vector per technology (one for all dissociated assays, one each for MERFISH, Xenium, CosMx, ISS), because spatial assays have systematically different counts. And human and mouse share a vocabulary built from orthologues, giving 20,310 tokens (16,981 orthologous, 3,178 human-only, 151 mouse-only).

## 3. Method

### 3.1 Overview

```text
raw counts ──> normalise to 10k ──> divide by technology-specific non-zero mean
          ──> rank expressed genes (descending), truncate/pad to 1,500
[ASSAY][ORGANISM][MODALITY] gene_1 gene_2 ... gene_n [PAD]...
          │  + learnable positional embeddings
          ▼
  12-layer Transformer encoder (PAD masked out of attention)
          │
          ├─ pretraining: predict masked tokens (MLM)
          └─ downstream: mean of last-layer gene tokens (context tokens excluded)
                         ──> linear head (linear probing) or full fine-tuning
                             niche / region / cell-type label, neighbourhood composition, density
```

### 3.2 Tokenisation and context tokens

Each cell becomes the list of its expressed genes sorted by normalised expression, so position in the sequence encodes relative expression and no expression value is fed explicitly. Spatial panels contain only hundreds to a few thousand genes, so spatial cells produce shorter sequences with more padding. The paper reports that embeddings stay stable when gene panels are artificially subsampled, which matters because rank encoding is sensitive to what genes are measured.

### 3.3 Pretraining

Masked language modelling with the BERT 80/10/10 scheme over gene and context tokens. Training took about 10 days on 12 A100 40GB GPUs. Ablations with equal cell counts show that a model trained only on dissociated data (even three times as much as the spatial data) does worse on the spatial tasks, and models trained on one species do poorly on the other — the authors read this as evidence that data diversity, not raw cell count, drives performance.

### 3.4 Cell embedding and the modality-token problem

The cell embedding is the average of the last-layer gene tokens. Context tokens are excluded because the modality token always had the largest output norm and, when included, cross-modality label transfer (spatial to dissociated) "did not work at all". The authors connect this to high-norm register-like tokens in vision transformers.

### 3.5 Downstream tasks

- **Spatial label prediction**: niche, region or cell-type labels from the dataset annotations, cross-entropy on a linear head.
- **Neighbourhood composition**: cell-type proportions within a radius chosen so the average neighbourhood has 10, 20, 50 or 100 cells; regression per radius.
- **Neighbourhood density**: number of cells within a fixed radius.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Niche (8 classes) and region (17 classes) prediction | MERFISH mouse brain, held-out sections | Fine-tuned Nicheformer has the highest macro F1 vs Geneformer, scGPT, UCE, CellPLM, scVI, PCA; linear probing roughly on par with high-dimensional PCA, which even beats it for region |
| Niche (zonation) prediction | CosMx human liver | Fine-tuned best; linear probing below scVI and PCA trained on the liver data, improved by extra pretraining on liver |
| Spatial-to-dissociated transfer | MERFISH brain classifier applied to scRNA-seq motor cortex | Selects the 9 motor-cortex-relevant of 33 cell types; niche and region predictions mostly sensible, with errors on some deep-layer excitatory neurons and on non-neuronal cells (84.7% of them placed outside isocortex or adjacent regions) |
| Neighbourhood composition | MERFISH brain, CosMx liver, CosMx lung; 4 radii | Fine-tuned best by MAE on brain and lung; on liver, scVI trained on a corpus subset matches it at large radii |
| Neighbourhood density | Xenium lung and colon, healthy vs cancer | Linear probe on Nicheformer beats scVI and PCA in MAE and R²; scVI and PCA probes give negative R² |

The most memorable result is that spatial properties such as neighbourhood density and niche can be read off a frozen embedding of expression alone, and that this only works well when the pretraining data include spatial cells. The attention analysis is suggestive rather than conclusive: later layers attend mostly to context tokens, middle layers to specific genes, and some heads in layers 9–10 differ between male and female AVPV cells for known sexually dimorphic genes.

Caveats: the main baselines (Geneformer, scGPT, UCE) are used only via linear probing while Nicheformer is also fine-tuned; PCA with many components is a strong competitor for linear probing; performance clearly drops for tissues and cell types that are rare in the corpus (liver, midbrain and hypothalamus types). Most numbers are only shown in figures.

## 5. Related work

- **[Geneformer](geneformer.md)**: Nicheformer adopts its rank-based tokenisation and MLM objective, changing the normalisation to be technology-specific and adding context tokens and a cross-species vocabulary.
- **[CellPLM](cellplm.md)**: the earlier model that included spatial cells; Nicheformer contrasts with it on data scale (about 54M vs 2M spatial cells) and on evaluating spatially defined tasks.
- **[Novae](novae.md)**: a contemporaneous spatial foundation model that takes the opposite design choice, building a graph over neighbouring cells and learning niche representations directly from spatial context.
- **[scGPT-spatial](scgpt-spatial.md)** and **[SToFM](stofm.md)**: later models that do use coordinates or neighbourhoods in pretraining, which is the extension the Nicheformer authors list as future work.

## 6. Limitations and open questions

- Spatial coordinates are not used in pretraining. The model learns "spatial" features only implicitly, through the composition of the corpus; whether it encodes position or simply cell identity correlated with position is not fully separated in the tasks (e.g. niche labels in brain are strongly tied to cell type).
- Performance depends on how abundant a tissue or cell type is in the corpus; 60% of the spatial cells are from brain.
- Discarding context tokens from the embedding fixes the modality bias but throws away information; the authors flag this as unresolved.
- Rank tokenisation on small targeted panels means spatial cells have very different sequence lengths and gene sets from dissociated cells; how much of the cross-modality alignment is due to the shared vocabulary vs the training data is not analysed.
- The benchmark is new and defined by the same authors, with few datasets per task; independent replication would be useful.
- No scaling study beyond comparison with smaller variants; 49.3M parameters is small relative to other foundation models.
