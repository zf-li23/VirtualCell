---
node: GeneCompass
status: done
filled: 2026-12-14
---

# GeneCompass

> A cross-species (human + mouse) Transformer encoder pretrained on ~102 million cells, whose gene tokens combine Geneformer-style ranking with absolute expression values and four kinds of prior knowledge (GRN, promoter sequence, gene family, co-expression), trained to recover both the identity and the value of masked genes.

| At a glance | |
|---|---|
| Architecture | Transformer encoder, 12 layers, 12 heads, hidden size 768 (over 100M parameters) |
| Input | Top 2,048 genes by normalised expression rank; per gene: ID + expression value + GRN / promoter / gene-family / co-expression embeddings, plus a species token; position embedding = rank |
| Objective | Masked gene modelling (15%): cross-entropy on gene ID + MSE on expression value |
| Parameters | over 100M |
| Training data | scCompass-126M corpus; 101,768,420 cells after QC (53.6M human, 48.2M mouse); 4 × 8 A800 GPUs for 9 days |

## 1. Problem and motivation

Gene regulatory networks are highly conserved across vertebrates, yet existing single-cell foundation models ([scGPT](scgpt.md), [Geneformer](geneformer.md), [UCE](uce.md), [scFoundation](scfoundation.md)) were each trained on human data only. Decades of genomics have also produced structured knowledge (regulatory elements, validated TF-target links, co-expression, gene families) that self-supervised models ignore. The authors further argue that inputs used so far, relative ranks alone (Geneformer) or binned values (scGPT), represent the transcriptome inadequately. GeneCompass aims to learn "universal" gene regulatory mechanisms by pretraining on both human and mouse, with prior knowledge injected into every gene token.

## 2. Core idea

- **Rank and value together.** As in Geneformer, the 2,048 most highly expressed genes (after normalisation) form the sequence, ordered by rank. Unlike Geneformer, each token also carries the gene's absolute expression value, and the model must reconstruct both the ID and the value of masked genes. The dual target gives stronger supervision and lets in silico perturbation change expression quantitatively, not just delete or move a gene.
- **Knowledge embedded at the input.** Four precomputed 768-d embeddings are attached to each gene: a GRN embedding from PECA2 networks built on ENCODE paired expression/accessibility data, a promoter embedding from DNABERT fine-tuned on 2,500-bp promoter sequences, and gene-family and co-expression embeddings learned with gene2vec from HGNC families and high-correlation gene pairs.
- **Shared vocabulary across species.** Human and mouse homologues share the same token (the human Ensembl ID); genes without homologues keep species-specific IDs. A species token is prepended to each cell. The vocabulary contains 36,092 genes, of which 17,465 are shared homologues.

## 3. Method

### 3.1 Overview

```text
cell (human or mouse) → QC → normalise, rank → top 2,048 genes
   │
per gene: [ID emb | value emb | GRN | promoter | family | co-expr] → 768-d
   + rank position embedding;   [species token] prepended
   │  15% of genes masked (ID, value and knowledge)
   ▼
12-layer Transformer encoder (768-d, 12 heads)
   │
   ├─ ID decoder    → CE on masked gene IDs
   ├─ value decoder → MSE on masked expression values   (loss = MSE + β·CE)
   ├─ special-token output → cell embedding
   └─ gene outputs        → contextual gene embeddings
```

### 3.2 Corpus and preprocessing

About 94% of the data came from public repositories (GEO, ArrayExpress, CNCB) reprocessed from raw reads with Cell Ranger. QC removed cells with fewer than 200 genes, samples with fewer than 4 cells, cells with more than 15% mitochondrial reads and cells whose gene count was an outlier, and restricted genes to protein-coding, lncRNA and miRNA. The corpus includes disease cells, cancer cells and cell lines. Organ composition differs by species (human dominated by nervous system, lung and brain; mouse more evenly spread).

### 3.3 Pretraining

Pretraining used batch size 10, AdamW with peak learning rate 5e-5 and 10,000 warm-up steps with linear decay, for 3 epochs. Ablations of prior knowledge used a smaller 6-layer, 256-d model on the ~55M human cells.

### 3.4 Downstream use and in silico perturbation

Cell type annotation adds a dense layer on the cell embedding. For GRN inference, drug dose response, expression profiling and perturbation, GeneCompass gene embeddings are plugged into existing tools (DeepSEM, CPA, DeepCE, GEARS) or into CAME for cross-species annotation. In silico overexpression moves a gene to the front of the ranking and sets its value either to its corpus median ("low") or to the cell's maximum ("high"); in silico knockout can reduce a gene's value progressively to half, a quarter and zero.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Homology in embeddings | Human vs. mouse B cells and other cell types | Homologous genes have higher embedding similarity than non-homologous ones; pretraining contributes more than prior knowledge |
| Corpus scaling | Annotation on human multiple sclerosis, pretraining on H, M, or H+M with increasing cells | Performance rises with corpus size; H+M beats H-only or equivalent mouse-only corpora; 6-layer GeneCompass beats Geneformer and scGPT at equal human corpus size |
| Single-species annotation | hMS, hLung, hLiver / mBrain, mLung, mPancreas | Macro F1 gains of 3–8% (human) and 10–19% (mouse) over Geneformer, and 21–28% / 16–25% over TOSICA |
| Cross-species annotation | CAME with GeneCompass gene embeddings, mouse → human, 7 dataset pairs | Comparable overall, better in 4 of 7 pairs; +7.5% on the retina pair NMDA-Mnseq |
| Perturbation | GEARS with GeneCompass embeddings, Norman Perturb-seq | MSE on top-20 DEGs down 15.4%; Spearman 79.8% → 82.0%; wrong-direction DEGs 336 → 290 |
| Dosage sensitivity | Fine-tuned on Geneformer's dosage-sensitive gene sets | AUC reaches 0.95, above Geneformer with equal training data |
| GRN inference / drug response | DeepSEM, CPA, DeepCE with embeddings | Best AUPRC on GRN inference; drug response comparable to Geneformer |
| Cell fate discovery | In silico overexpression in human ESCs toward gonadal fate | Top candidates NR2F1, NR5A1, WT1, TCF21, GATA4; overexpressing NR5A1 or GATA4 in hESCs induced gonadal marker programs in the lab |

The most memorable points are the evidence that adding mouse data helps human tasks, and the wet-lab validation of in silico-predicted fate regulators. Caution: many downstream results are obtained by swapping GeneCompass embeddings into another tool, so they measure embedding quality inside that pipeline; comparisons with scGPT are sparse; and several "scaling" claims are drawn from curves in figures without full tables in the main text.

## 5. Related work

- **[Geneformer](geneformer.md)**: GeneCompass adopts its top-2,048 rank-based context and in silico deletion analyses, adds absolute values as a second reconstruction target, knowledge embeddings and mouse data, and compares against both the original and a version retrained on the same corpus.
- **[scGPT](scgpt.md)**: represents values with bins; GeneCompass argues for raw values plus ranks and benchmarks against it on annotation and GRN inference.
- **[UCE](uce.md)**: another cross-species approach, which aligns species through protein language model embeddings of genes rather than homology-mapped token IDs.
- **[scFoundation](scfoundation.md)**: contemporaneous ~100M-parameter human model that keeps all genes with read-depth-aware value regression, in contrast to GeneCompass's top-2,048 ranked context.

## 6. Limitations and open questions

- The authors note only two species are used and suspect that adding more could be offset by species-specific patterns; enhancers, protein sequences and other omics are not yet incorporated.
- Prior-knowledge embeddings are fixed inputs; the ablation shows a benefit on annotation, but the relative contributions of the four knowledge types are only summarised in supplementary tables.
- The loss-balancing weight β and how the expression value is embedded are not specified in the main text.
- Using only the top 2,048 genes means lowly expressed regulators are often absent from the context, which limits in silico perturbation of such genes.
- Fine-tuning hyperparameters were tuned for every method, but some baselines (scGPT) were taken from published results, making comparisons uneven.
