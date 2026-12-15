---
node: Novae
status: done
filled: 2026-12-14
---

# Novae

> A self-supervised graph attention model that embeds each cell's local neighbourhood and clusters it onto learned prototypes with a SwAV-style swapped-assignment loss, giving zero-shot, batch-corrected, hierarchical spatial domains across slides with different gene panels.

| At a glance | |
|---|---|
| Architecture | Panel-invariant cell embedding (gene embeddings, optionally initialised from scGPT) → graph attention network on local subgraphs → attention pooling → prototype projection |
| Input | Delaunay graph of cells (edges > 80 µm cut); a subgraph of cells within 2–3 edges of a centre cell (about 15–80 cells), with log-normalised expression as node features |
| Objective | SwAV: predict the optimal-transport-balanced prototype assignment of one subgraph from a nearby subgraph (swapped cross-entropy) |
| Parameters | not reported; released model about 128 MB |
| Training data | About 30M cells, 78 slides, 18 tissues, Xenium / MERSCOPE / CosMx, human and mouse |

## 1. Problem and motivation

Spatial domain methods such as STAGATE, GraphST, SpaceFlow and SEDR work well on one slide (often Visium), but break down on multi-slide studies. They need a fixed gene set, so slides with different panels must be cut to the gene intersection or trained separately; they are sensitive to batch effects and depend on Harmony for correction and Leiden or mclust for clustering, which must be rerun for every resolution and becomes the bottleneck on millions of cells; and even with a shared panel they tend to find slide-specific domains. The authors want a single pretrained model that can be applied to any panel, tissue or imaging technology and directly outputs comparable domains across slides.

## 2. Core idea

Treat a cell's neighbourhood as the "image" in SwAV. Two subgraphs centred on nearby cells (a few edges apart) should belong to the same spatial domain, so the model is trained to predict the cluster assignment of one from the other. The clusters are a set of learnable prototypes (typically 512), and assignments are balanced by Sinkhorn optimal transport.

This design gives three things almost for free. Because each mini-batch contains cells from one slide and optimal transport forces assignments to spread over prototypes, the same domains are matched across slides — batch correction is a by-product of the objective. Because the prototypes are elementary domains, hierarchical clustering of prototypes yields domains at any resolution without reclustering cells. And because cells are first embedded by summing normalised gene embeddings weighted by expression, any gene panel maps to the same space.

A key modification for multi-tissue pretraining: plain SwAV would force every slide to use all prototypes, which is wrong when tissues have different domains. Novae keeps a per-slide record of which prototypes it uses and restricts optimal transport to those (while guaranteeing a minimum fraction ρK are shared), so tissue- or disease-specific domains can exist.

## 3. Method

### 3.1 Overview

```text
slide: cells + coordinates + expression (any panel)
   │ Delaunay graph, cut edges > 80 µm
   ▼
pick cell i and cell j (n_view edges away) ──> subgraphs G_i, G_j (n_local = 2–3 hops)
   │ augment: pseudo batch effect noise, random gene-panel subset
   ▼
panel-invariant cell embedding: Σ_g x_g · v_g / ||v||   (v_g: gene embedding, scGPT-initialised + linear layer)
   │
   ▼
GAT layers on subgraph ──> attention aggregation ──> z_i, z_j (neighbourhood representations)
   │
   ▼
softmax over prototypes c_1..c_K ──> p_i, p_j
Sinkhorn OT (restricted to slide's prototypes) ──> q_i, q_j
loss = CE(q_j, p_i) + CE(q_i, p_j)
   │
inference: z ──> nearest prototype ──> cut prototype tree at desired level ──> domain
```

### 3.2 Panel-invariant cell embedding

Each gene has an embedding vector; for a given panel the embeddings of its genes are L2-normalised and combined with the cell's scaled expression. The authors liken it to a PCA where the components are trainable gene programs. Gene embeddings can be initialised from scGPT's pretrained gene embeddings, kept frozen and followed by a trainable linear layer, to avoid drift for genes not in the training data. For spatial proteomics the gene embeddings are replaced by PCA components of the cell-by-protein table.

### 3.3 Graph encoder on local subgraphs

A GAT runs on subgraphs rather than the whole slide. This bounds memory (subgraphs are built on the fly, so VRAM is roughly the model plus a mini-batch) and lets the network be deep without mixing information from cells hundreds of microns apart, which would happen with a deep GNN on the full graph. An attention pooling layer turns node features into one neighbourhood vector per centre cell.

### 3.4 Augmentations

Two augmentations specific to spatial data: a "pseudo batch effect" (gene-wise exponential scaling and Gaussian shift applied to a whole subgraph) and random subsetting of the gene panel to a fraction γ, imitating different machines or panel changes.

### 3.5 Zero-shot use, fine-tuning and batch correction

For a new dataset, zero-shot mode computes z for all cells and runs K-means to obtain new prototypes; fine-tuning additionally retrains for a few epochs. Domain labels are already aligned across slides, and if aligned embeddings are needed, each slide's domain centroid is translated onto that of the slide with most cells in that domain. Optional H&E integration fuses pathology foundation model (CONCH) patch embeddings with the graph representation through an MLP.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Multi-panel domain identification | Breast, MERSCOPE + Xenium slides with different panels (baselines on 185 shared genes + Harmony + mclust) | Novae, zero-shot and fine-tuned, has higher FIDE (domain continuity) and lower JSD (cross-slide homogeneity) than SpaceFlow, GraphST, SEDR, STAGATE, NicheCompass and Scanpy at 7, 10 and 15 domains |
| Multi-panel domain identification | Colon slides with little panel overlap (baselines trained per slide) | Novae again best on both metrics |
| Synthetic ground truth | 5 slides, 7 domains, shared panel, 5 seeds | Highest ARI and FIDE, with low variance in ARI |
| Over-correction test | Mouse brain slide with domains removed; Xenium v1 vs Xenium 5k with half the slide removed | High FIDE and low post-split JSD; GraphST, SpaceFlow, STAGATE and Scanpy under-correct |
| Runtime | Up to millions of cells | Faster end to end than baselines because Harmony/Leiden, which can take days on 6M cells, are not needed |
| Proteomics and H&E | CosMx protein head-and-neck cancer (8 patients); Xenium 5k lung + H&E | Finds a Treg-enriched domain reduced in MGC-positive patients (P = 0.0028); Novae + CONCH gets higher FIDE than either alone |

The most useful takeaway is the use of SwAV's balanced assignments as a built-in, spatially aware batch correction, combined with prototypes that make domain resolution a cheap post-hoc choice. Caveats: evaluation relies largely on FIDE and JSD, which reward smooth and cross-slide-consistent domains rather than biological correctness; only the synthetic benchmark has ground-truth labels. Downstream analyses (lymph node PAGA trajectories, aging pathway scores in an Alzheimer's model, SVGs) are qualitative demonstrations.

## 5. Related work

- **[SwAV](https://arxiv.org/abs/2006.09882)**: the vision self-supervision method Novae adapts, replacing image crops with neighbouring subgraphs and adding slide-restricted prototypes for multi-tissue data.
- **[STAGATE](https://doi.org/10.1038/s41467-022-29439-6), [GraphST](https://doi.org/10.1038/s41467-023-36796-3), [SpaceFlow](https://doi.org/10.1038/s41467-022-31739-w), [SEDR](https://doi.org/10.1186/s13073-024-01283-x)**: per-dataset graph models for spatial domains; Novae's main benchmark targets, contrasted on panel flexibility, native batch correction and not needing external clustering.
- **[scGPT](scgpt.md)**: source of the initial gene embeddings that make the cell embedding panel-agnostic.
- **[Nicheformer](nicheformer.md)**: a contemporaneous spatial foundation model with the opposite emphasis — a transformer on single-cell gene tokens without coordinates, versus Novae's graph model whose unit is the neighbourhood rather than the cell.

## 6. Limitations and open questions

- The pretrained model uses spatial transcriptomics only; proteomics and H&E require training on the user's data, which the authors attribute to the lack of large paired datasets.
- Representations are of neighbourhoods, not cells; Novae is not designed for cell-level tasks such as annotation.
- Subgraph radius (n_local) and view distance (n_view) set the spatial scale of the domains; the paper explores them in supplementary experiments, but a single pretrained setting may not suit all tissues or spot-based data.
- Restricting prototypes per slide trades off over- vs under-correction through thresholds and ρ; how sensitive results are to these hyperparameters across new tissues is not clear from the main text.
- The architecture size (number of GAT layers, dimensions) is not given in the main text; only the 128 MB model size is reported.
- Performance degrades on heavily damaged tissue (drops reported at 60% slide degradation in supplementary experiments).
