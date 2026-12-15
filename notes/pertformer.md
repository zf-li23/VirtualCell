---
node: PertFormer
status: done
filled: 2026-12-14
---

# PertFormer

> PertFormer is a 3-billion-parameter, gene-centred model that predicts each gene's expression in a single cell from the DNA sequence and chromatin accessibility of all accessible elements within ±300 kb of its TSS. It is pretrained first on bulk ENCODE epigenomes, then on paired single-cell multiome data, so perturbations can be simulated zero-shot by editing the accessibility input (erase an enhancer, remove or insert ATAC signal at TF motifs).

| At a glance | |
|---|---|
| Architecture | Two modules, three Transformer blocks of about 1B parameters each (20 layers, d_model 2048). **Elementary**: DNA + epigenomic signals of a 1,024-bp element in 128-bp bins → element embedding. **Regulatory**: up to 150 element embeddings around a gene, with TSS-distance embeddings, attention pooling and a cross-attention Transformer → gene expression |
| Input | Per gene per cell: consensus scATAC peaks within ±300 kb of the TSS, each with its DNA sequence and accessibility signal. Elementary pretraining also uses 7 bulk tracks (H3K4me3, H3K4me1, H3K27ac, H3K27me3, H3K9ac, DNase, CTCF) |
| Objective | Elementary: self-supervised prediction of held-out ("Preserved") omic channels from selected ones, plus masked reconstruction. Regulatory: regression of single-cell gene expression from DNA + scATAC (Elementary frozen) |
| Parameters | about 3B |
| Training data | bulkMultiomeCorpus-55b (ENCODE, 34 cell lines and tissues, >55 billion bp) and scMultiomeCorpus-1.5b (10x Multiome, 1.5 billion paired gene × cell samples from about 1 million cells) |

## 1. Problem and motivation

Perturbation experiments (CRISPRi, Perturb-seq) cover few genes and few cell types. Existing models each miss part of the picture. DNA models (Enformer, Borzoi) can simulate sequence mutations but not epigenetic edits or targeted gene perturbations. Transcriptomic foundation models change only a handful of input genes during in silico perturbation (under 0.1%), so their outputs barely move zero-shot, and they usually need fine-tuning on scarce perturbation data. Multiomic models such as GET use motifs and accessibility but ignore long sequence context and histone/TF features that single-cell data do not measure. The authors wanted one model that combines bulk epigenomic richness with single-cell heterogeneity and predicts perturbation effects without any task-specific training.

## 2. Core idea

- **Gene as the sample, perturbation as an input edit.** Each training example is one gene in one cell: its cis-regulatory neighbourhood (DNA + accessibility of ±300 kb elements) → its expression. This multiplies the sample count to gene × cell (1.5 billion) and makes perturbation a direct, causal-style intervention on the input. Silencing an enhancer means zeroing its ATAC. A TF knockout means removing ATAC at that TF's motif sites, and a knock-in means inserting signal at motif loci.
- **Bulk-to-single-cell transfer through a frozen element encoder.** The Elementary module learns, from ENCODE, how DNA and one assay relate to the others (for example, predicting histone marks from DNase + sequence). Frozen and applied to scATAC + DNA, it brings implicit histone and TF-binding features into single cells, where those assays are not measured.

## 3. Method

### 3.1 Overview

```text
                PertFormer-Elementary (pretrained on bulk ENCODE, then frozen)
1,024-bp element: DNA + any subset of {DNase/ATAC, H3K4me3, H3K4me1, H3K27ac,
                  H3K27me3, H3K9ac, CTCF}
  → multiomic embedding + position-1 embedding (128-bp bins)
  → Transformer-1 (per-bin features) → Transformer-2 over bin [CLS]s
  → element embedding

                PertFormer-Regulatory (pretrained on single-cell multiome)
gene g, cell c: consensus scATAC peaks within ±300 kb of TSS (≤150 elements)
  → Elementary(DNA + scATAC) per element → attention pooling
  → + TSS-distance embedding (replaces positional embedding)
  → Transformer block with cross-attention among elements
  → 2-layer MLP → expression of g in c

zero-shot use: attention scores (element → gene importance),
               attention features (cell clustering, master regulators),
               in silico KO/KI by editing ATAC input
```

### 3.2 Pretraining

- **Elementary**: the omic channels of an element are randomly split into a Selected group and a Preserved group. The model predicts the Preserved channels from the Selected ones while Transformer-1 also does masked reconstruction on the Selected group. This teaches it to impute missing assays from whatever is present.
- **Regulatory**: with Elementary frozen, it is trained to predict single-cell expression of genes from DNA + scATAC on the scMultiomeCorpus. Parameters are shared across all genes. 10% of cells are held out for validation and 10% for test, with early stopping on single-cell expression PCC.

### 3.3 Zero-shot readouts

- **Attention Score**: attention-derived importance of each element for a gene, used to rank enhancer–gene pairs and find functional elements.
- **Attention Feature**: a per-cell regulatory profile across genes, used for clustering and to find cell-type-specific TFs via motif analysis on highly attended regions.
- **In silico perturbation**: edit ATAC signals at selected loci, then compare predicted expression with wild type.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Functional element detection | Attention Score vs ChIP-seq of B-cell master regulators (PAX5, EBF1, POU2F2) | Mean SCC 0.810 in pretrained cells. In unseen CRC tumour cells, 0.783 vs SP1/FOSL1 ChIP-seq, against 0.582 for the pseudobulk scATAC signal |
| Cell clustering and GRNs | PBMC Attention Feature | 80.9% concordance with scRNA-based annotation. Recovers known master regulators (PAX5, EBF1, TCF7, LEF1, CEBPB, IRF8, EOMES, TBX21…). GRN overlap with SCENIC+ 46.7% |
| Enhancer–gene pairs | K562 CRISPRi-FlowFISH; VISTA mouse enhancers; vs ATAC, H3K27ac, linear regression, Enformer, SCARlink, GET | Average auPRC gains of 60.3% (11.2–160.3% across distance bins) and 116.4% (10.7–350.4%) over the best existing method |
| Enhancer/repressor KO | CRISPRi-validated enhancer–gene and repressor–gene pairs in K562 | Direction correct for 78.2% of up- and 79.5% of down-regulated genes; macro-F1 0.759; PCC_delta 0.525 |
| TF KO / KI | ENCODE TF knockouts; Norman Perturb-seq (KI); vs SCENIC+, scGPT, scFoundation | Macro-F1 0.789 (KO) and 0.754 (KI); PCC_delta 0.768 and 0.690. Zero-shot baselines have macro-F1 < 0.5 and PCC_delta < 0.15. Zero-shot PertFormer is 14.8–29.9% better than baselines fine-tuned on Perturb-seq. Random-locus controls show no signal |
| Reprogramming | OSKM knock-in in fibroblasts, cardiomyocytes, B cells; vs Geneformer, scFoundation | Mean macro-F1 0.795 for DEG direction. Cosine similarity to hESC rises from 0.215 to 0.747. In mouse NPCs, 33.78% of cells reach an mESC-like state |
| Cancer targets | Predicted THAP2 (TNBC) and ZIK1 (ovarian) as novel tumour-promoting TFs | siRNA knockdown shifts expression toward normal epithelium and reduces proliferation and migration. Low expression is associated with better survival |

The idea worth keeping is that modelling expression as a function of the cis-regulatory input makes perturbation a direct input edit. That gives zero-shot perturbation predictions that actually move, unlike gene-token models where only a few input tokens change. Cautions: TF KO/KI is simulated by editing accessibility at motif sites, a strong simplifying assumption (it ignores TF expression and trans effects beyond what accessibility encodes). Gains are mostly reported as relative percentages over the best baseline, and baseline implementations are in the supplement. Several analyses (master regulators, tumour state transitions) are qualitative.

## 5. Related work

- **[GET](get.md)**: the closest predecessor. Both predict expression from chromatin context over a long window. GET uses motif-scored peaks of pseudobulk cell types. PertFormer uses raw DNA plus bulk-pretrained element embeddings, works per single cell and per gene, and is about two orders of magnitude larger. GET is one of its enhancer–gene baselines.
- **[Enformer](https://doi.org/10.1038/s41592-021-01252-x) / [Borzoi](https://doi.org/10.1038/s41588-024-02053-6)**: sequence-to-function models covering similar windows, but without cell-specific accessibility as input, so they cannot simulate epigenetic or TF perturbations in a given cell.
- **[scGPT](scgpt.md), [scFoundation](scfoundation.md), [Geneformer](geneformer.md)**: the transcriptomic baselines for perturbation and reprogramming. PertFormer's argument is that gene-token models only learn correlations among genes and barely respond to zero-shot edits.
- **[SCARF](scarf.md)** and other RNA+ATAC models: also use paired multiome data, but model the cell as a whole rather than one gene's cis-regulatory neighbourhood.

## 6. Limitations and open questions

- Single-cell inputs carry only accessibility. Histone and TF information comes from an encoder trained on bulk cell lines, and how faithfully it transfers to primary single cells is not directly tested.
- Perturbation is modelled as changes in accessibility. A TF knock-in "inserts the highest ATAC peak" at motif loci, so the model cannot represent effects that do not act through accessibility, and it predicts each gene independently (no trans-propagation between genes beyond shared inputs).
- Each gene and cell needs a forward pass through about 3B parameters across up to 150 elements, so genome-wide, all-cell inference is expensive. The paper does not discuss compute cost in the main text.
- Benchmarks rely on baselines run by the authors with details in the supplement. Relative percentage gains (20.9–480.2% in the abstract) are hard to interpret without the absolute numbers.
- The authors report in the supplement that larger models, more data and longer inputs help. I did not check those curves.
