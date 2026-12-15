---
node: Scimilarity
status: done
filled: 2026-12-14
---

# Scimilarity

> A metric-learning encoder trained with Cell-Ontology-aware triplets plus a reconstruction term, so a cell's nearest neighbours in a 23.4-million-cell reference can be searched in milliseconds to find similar cell states across studies, tissues and diseases.

| At a glance | |
|---|---|
| Architecture | Fully connected encoder (28,231 genes → 1024 → 1024 → 1024 → 128, unit-normalised) with a decoder used only for the reconstruction loss |
| Input | Log-normalised expression over a fixed human gene list (10x Chromium sc/snRNA-seq) |
| Objective | `(1−β)·MSE + β·triplet`, with triplets sampled by Cell Ontology relations; the chosen model uses β = 0.001, margin 0.05 |
| Parameters | not reported |
| Training data | Trained on 7.9M cells from 56 studies with 203 Cell Ontology terms; searchable reference of 23.4M cells from 412 studies |

## 1. Problem and motivation

Public scRNA-seq now covers tens of millions of human cells, but there was no practical way to ask "where else in the body, in which diseases, or in which in vitro system does this cell state appear?" Such a question needs a single representation that works on new datasets without retraining, a similarity measure that is robust to technical noise and generalises to unseen states, and a search that scales to tens of millions of cells. Unsupervised embeddings (PCA, autoencoders such as scVI) preserve the input but do not learn a similarity that transfers across studies. Integration methods must be refit on every new dataset.

The authors borrow the face-recognition recipe: train a metric-learning model on annotated data so that similar cells land close together, then use nearest-neighbour search as the query engine.

## 2. Core idea

Two ideas carry the model.

1. **Ontology-aware triplets.** Anchor and positive share a Cell Ontology term and come from different studies; the negative has a term that is not an ancestor or descendant of the anchor's. Pairs with a vertical relationship ("T cell" vs "CD4+ T cell") are treated as ambiguous and never sampled. This lets 56 studies annotated at different granularities be used without manually flattening labels.
2. **Mixing triplet loss with reconstruction.** Pure triplet loss collapses each cell type into a tight cluster and loses within-type state, which is exactly what a state query needs. Adding an MSE reconstruction loss keeps that variation. Sweeping β showed a trade-off: reconstruction-heavy models query better, triplet-heavy models integrate better. The released model sits at β = 0.001, very close to an autoencoder, yet the small triplet term still structures the space by cell type.

Because the space is a unit hypersphere learned by metric learning, "most similar cells" is simply the k-nearest-neighbour set, which an approximate index (hnswlib) can return across the whole reference in tens of milliseconds.

## 3. Method

### 3.1 Overview

```text
training:  anchor ─┐                    ┌─► decoder g ─► MSE(anchor)
           positive├─► shared encoder f ┤
           negative┘   (MLP → 128-d, L2)└─► triplet loss (margin α)
                     triplets sampled by Cell Ontology, anchor/positive from different studies

inference: new cell ─► f ─► 128-d ─► hnswlib kNN over 23.4M reference
                                      ├─► k=50 vote → cell type annotation
                                      ├─► query centroid → similar cells, tabulated by study/tissue/disease
                                      └─► distance to training data → representation confidence
```

### 3.2 Encoder and loss

The encoder maps 28,231 genes through three 1,024-unit hidden layers to 128 dimensions, followed by L2 normalisation. A fixed hypersphere makes the margin mean the same thing from run to run. Training uses heavy dropout (40% on the input, 50% on hidden layers). Reconstruction is computed on anchors only. 50 million triplets are sampled with weighting by study and cell type to offset dataset size imbalance, and hard-triplet mining keeps the informative ones. The paper tested 18 combinations of margin and β on 15 held-out studies.

### 3.3 Uses of the embedding

- **Annotation**: kNN (k = 50) vote against the annotated reference, with no clustering and no fine-tuning. One model re-annotated all 23.4M cells to a common set of 74 labels.
- **Cell search**: the query is a single cell or the centroid of a group. The software reports query coherence and lets results be filtered by metadata and score.
- **Confidence / outliers**: similarity to training cells flags cells the model represents poorly.
- **Interpretation**: Integrated Gradients on the embedding distance yields gene attributions for a cell type or state against a chosen background.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Query fidelity | Correlation of similarity to a query state with a retrieval gene-signature score | Spearman ρ = 0.77, against 0.54 for scFoundation and 0.59 for scGPT; myofibroblast query ρ = 0.36 against −0.19 (scGPT) and −0.17 (scFoundation) |
| Integration | Two kidney, two PBMC and two lung datasets plus all 15 held-out studies, against Harmony, scVI, Scanorama and scArches | Higher cell-type ASW and comparable graph connectivity, but less study mixing, with no fitting on the test data |
| Annotation | Healthy kidney with labels restricted to the author's set | 86.5%, against scANVI 85.2%, CellTypist 90.4% and TOSICA 87.2%, all trained on this dataset |
| Annotation | Held-out CITE-seq PBMC, 22 immune subsets | 75.3%, against scANVI 52.2%, CellTypist 59.1% and TOSICA 44.4% |
| Search speed | 23.4M-cell reference | Top 10,000 cells in 0.05 s; scoring with a literature gene signature took 2 h 46 min |
| Fibrosis-associated macrophage (FM) search | ILD macrophage centroid queried over about 2.5M monocytes/macrophages | Of the top 1% hits, 93.7% were from lung; FM-like cells also appeared in some PDAC, uveal melanoma and colon cancer samples |
| In vitro model discovery | Same query over 17 in vitro studies | Top hit was PBMCs in a 3D hydrogel HSC-expansion culture; the authors' replication gave 41.5% FM-like myeloid cells at day 8 |

The most memorable outcome is the wet-lab loop. A database search proposed an unexpected culture system that reproduces a disease macrophage state, and replication confirmed it. That is a concrete demonstration of retrieval as a discovery tool. Some caveats apply to the comparisons. The foundation-model baselines (scGPT, scFoundation) are judged against gene-signature scores, which is a proxy for query quality, not ground truth. The integration results also show SCimilarity mixes studies less than dedicated methods. Training is restricted to 10x data, although cross-platform tests on seven platforms were reasonable.

## 5. Related work

- **[SATURN](saturn.md)**: also learns a cell space with triplet loss, but it uses weak within-species labels to align species and is trained per task. SCimilarity uses ontology labels across 56 human studies to build one reusable reference.
- **[scGPT](scgpt.md)** and **[scFoundation](scfoundation.md)**: generative transcriptome foundation models used as query baselines. Their embeddings tracked state-specific signatures much worse, which the authors read as an argument for explicitly metric-learned spaces.
- **[scCello](sccello.md)**: also uses the Cell Ontology to shape cell embeddings, but inside transformer pretraining with ontology-relational losses, not as a triplet sampler for an MLP.
- **[INSCT (batch-aware triplet networks)](https://doi.org/10.1038/s42256-021-00361-8)**: earlier single-cell triplet-loss integration. SCimilarity scales the idea to tens of millions of cells and adds ontology-aware sampling and reconstruction.

## 6. Limitations and open questions

- Human only, and trained only on 10x Chromium data. Cancer cells, cell lines and iPSC-derived cells were excluded, and the authors report weaker performance on fetal samples, granulocytes, HSPCs and intermediate progenitor states.
- Annotation is limited to Cell Ontology terms observed in training. Search itself is annotation-free, but query results depend on how the query profile is defined (a single cell, a cluster centroid, or a signature-selected group), which involves subjective choices.
- The reference contains duplicated samples reposted across GEO studies. Duplicates were removed between train and test, but not within the full search reference.
- With β = 0.001 the model is mostly an autoencoder. How much of the query quality comes from the triplet term, and how much from the large and diverse training corpus, is not cleanly separated.
- The fixed 28,231-gene input means gene-list mismatches must be handled by zero-filling or mapping. The main text does not detail how missing genes affect embeddings.
