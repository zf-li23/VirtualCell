---
node: SATURN
status: done
filled: 2026-12-14
---

# SATURN

> Integrates scRNA-seq data from species with different gene sets by grouping genes into protein-language-model-derived "macrogenes", then learning a shared cell embedding with weakly supervised metric learning.

| At a glance | |
|---|---|
| Architecture | Gene-to-macrogene weight layer + MLP encoder; ZINB autoencoder pretraining, then triplet-loss fine-tuning |
| Input | Raw counts per species, ESM2 protein embeddings for every gene, within-species cell-type labels or clusters |
| Objective | ZINB reconstruction + protein-similarity regularizer on macrogene weights; then triplet margin loss with cross-species mutual-nearest-neighbour positives |
| Parameters | not reported |
| Training data | Trained per integration task, not a pretrained foundation model; largest demo is a 335,000-cell, three-species mammalian atlas |

## 1. Problem and motivation

Cross-species integration usually keeps only one-to-one homologous genes. That throws away a large share of each species' genes, and the loss grows with every species added, because a gene must have a homolog in all of them. Sequence-alignment approaches such as SAMap use weighted gene relationships, but they depend on alignment thresholds and miss remote homology. Existing integration methods (Harmony, scVI, Scanorama) treat genes as anonymous columns and know nothing about what a gene does.

The authors wanted cell embeddings that can be computed for any species with a reference proteome, regardless of genomic similarity, and that keep an interpretable gene-level space for downstream analysis such as differential expression.

## 2. Core idea

Represent each gene by the protein-language-model embedding of the protein it encodes, and soft-cluster genes from all species into **macrogenes**: groups of genes with similar protein embeddings. Each cell is projected from its own species' genes into the shared macrogene space through learned, non-negative gene-to-macrogene weights. Because protein embeddings capture function and remote homology, genes without one-to-one homologs still land in a common feature space.

On top of that shared space, a cell encoder is trained so that distances reflect cell identity. Supervision is weak: only within-species labels (or clusters) are used, never cross-species matches. Cross-species positives are found by mutual nearest neighbours in the current embedding, so the model aligns species without being told which cell types correspond.

## 3. Method

### 3.1 Overview

```text
species s counts X_s ──log1p──► W_s^T (gene→macrogene weights) ──► LayerNorm ──► ReLU
                                   ▲                                      │
     ESM2 protein embeddings ─ k-means init                    macrogene expression e_c
                                                                          │
                                                                    encoder f (2-layer MLP)
                                                                          │
                                                                   cell embedding z_c
                                              ┌───────────────────────────┴──────────────┐
                              stage 1: ZINB decoder (μ, dropout, θ)        stage 2: triplet loss
                              + protein-similarity loss on W                (within-species labels,
                                                                            cross-species MNN positives)
```

### 3.2 Macrogenes

Protein embeddings for all genes across species (one vector per gene, averaged over its protein products) are clustered with k-means; each centroid is a macrogene. Initial weights are a decreasing function of each gene's ranked distance to the centroid, so a gene weighs most on the macrogenes nearest to it. The weights stay strictly positive and are trained. A cell's macrogene expression is `ReLU(LayerNorm(W_s^T log(X+1)))`, so each gene either contributes positively to a macrogene or not at all. A macrogene is interpreted by its highest-weight genes, and the paper notes that a gene's mean expression is almost uncorrelated with its maximum weight (0.08 in frog, 0.05 in zebrafish).

### 3.3 Training

- **Pretraining.** An autoencoder reconstructs counts with a ZINB likelihood (scVI-style mean, dropout and dispersion heads). A regularizer encodes the weight matrix with a small network and penalizes the mismatch between cosine similarities of encoded weights and of protein embeddings for randomly paired genes, keeping macrogene membership faithful to protein similarity. An optional one-hot species condition did not help and was disabled in all experiments.
- **Metric learning.** Starting from the pretrained encoder, a triplet margin loss with cosine distance (margin 0.2) is optimized. Anchors come from each within-species label. A positive is a cell from another species that is a mutual nearest neighbour, accepted only if the round trip lands on a cell with the anchor's label. Negatives carry a different label from both anchor and positive, and triplets are filtered as semi-hard.

### 3.4 Macrogene differential expression

Since every cell has macrogene values, standard differential expression can be run on macrogenes per cluster. This finds markers that have no one-to-one homolog, and it can also compare the same cell type between species.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Cross-species label transfer | Frog and zebrafish embryogenesis (97k and 63k cells); logistic classifier trained on zebrafish embeddings, tested on frog; ceiling 93% | SATURN 85.8% median accuracy over 30 runs, reported as a 119% gain over the next best method, SAMap; Harmony, scVI and Scanorama on one-to-one homologs did worse still |
| Homology recovery | Fraction of macrogenes whose top-ranked frog and zebrafish genes contain a BLASTP homolog pair | 56% with the top gene per species and 91.2% with the top 10, against 0.25% and 18.8% for random assignment |
| Atlas building | Tabula Sapiens, Tabula Microcebus and Tabula Muris, 335k cells, nine tissues | Major cell types aligned; flagged a mouse "macrophage" subcluster that groups with granulocytes and expresses Cd55 but not Cd74, i.e. a likely misannotation |
| Reannotation | AH atlas, 50k cells from five species | 21 beam, fibroblast, JCT and corneal endothelium labels regrouped into five broad clusters, for example mouse beam A/Y as fibroblasts |
| Divergent gene function | Glaucoma genes in the AH atlas | Human MYOC links to a different macrogene than the other four species' Myoc, sharing it with human A2M |

The most useful result is that functionally grouped genes can stand in for strict homology. The ionocyte claudin macrogene, for instance, is built from claudins that cannot be mapped one-to-one, so a homolog-only analysis would never find it. Treat the headline numbers with some care. The quantitative comparison rests mainly on one species pair, SAMap was run in a weakly supervised mode chosen by the authors, and the unsupervised baselines get no labels at all while SATURN uses within-species labels. Robustness to the protein language model (ESM2, ESM1b, ProtXL) and to the number of macrogenes appears only in extended data.

## 5. Related work

- **[SAMap](https://doi.org/10.7554/eLife.66747)**: the main cross-species baseline. It builds a gene graph from BLASTP sequence similarity, whereas SATURN replaces sequence alignment with protein-language-model embeddings and learns the gene grouping.
- **[scVI](https://doi.org/10.1038/s41592-018-0229-2)**: SATURN's pretraining stage reuses its ZINB autoencoder likelihood but puts the learned macrogene layer in front of the encoder.
- **[UCE](uce.md)**: from the same group. It keeps the idea of representing genes by ESM2 protein embeddings but turns it into a large pretrained transformer that embeds cells from any species zero-shot, with no per-task training and no cell labels.
- **[TranscriptFormer](transcriptformer.md)**: also uses ESM-2 gene embeddings to cover many species, but as a generative model pretrained across 12 species.

## 6. Limitations and open questions

- It needs a reference proteome for every species. Averaging embeddings over a gene's protein products ignores splicing.
- It needs within-species cell clusters or labels as input. Their resolution affects what can be aligned, and very rare types (such as germline, with tens of cells per species) were not aligned.
- It is trained per integration problem, so it does not provide a reusable embedding for new data the way later pretrained cell models do.
- A macrogene cannot always be given a clear biological function. The paper itself says explicit functional interpretation is not always possible.
- The main text does not give the default number of macrogenes or the embedding size used in each experiment. Those details sit in supplementary material I did not check.
