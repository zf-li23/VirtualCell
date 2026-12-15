---
node: ChromFound
status: done
filled: 2026-12-14
---

# ChromFound

> ChromFound is a scATAC-seq foundation model that represents each open chromatin region (OCR) by its genomic coordinates and continuous accessibility rather than by a vocabulary ID, and processes genome-wide OCR sequences with a hybrid of windowed self-attention and Mamba, pretrained by masked reconstruction on 1.97 million cells.

| At a glance | |
|---|---|
| Architecture | 4 hybrid encoder layers, each Window Partition Self-Attention (window 256 OCRs) followed by a Mamba block; hidden size 128, Mamba projected down to 32 |
| Input | All OCRs of a dataset, in genomic order. Each token = chromosome embedding + sinusoidal embeddings of start and end coordinates + linear embedding of normalised, log-transformed accessibility |
| Objective | Masked reconstruction (MSE) over masked positions, masking both zero and non-zero OCRs (xTrimoGene-style) |
| Parameters | not reported; very small model (4 layers, hidden size 128) |
| Training data | 1.97 million pretraining cells from 30+ tissues and 6 disease categories (2.64 million collected; 0.67 million held out for benchmarking); about 1.86 trillion training tokens claimed |

## 1. Problem and motivation

The authors name three obstacles to a scATAC-seq foundation model:

1. **Dimensionality and sparsity.** A cell spans up to millions of OCRs, with under 1% accessible. Standard Transformers cannot take inputs that long, and the usual workarounds (gene activity scores, highly variable peaks, binarisation) throw information away.
2. **No standard feature space.** Peak sets differ between datasets, tissues and platforms, so a dictionary of tokens like those used for genes does not transfer. Existing deep models (SCALE, SCALEX, CASTLE, scBasset) are trained per dataset and have poor zero-shot behaviour.
3. **Genomic information and accessibility are used separately.** VAEs model the count matrix without sequence position. scBasset-like models predict binary accessibility from sequence.

## 2. Core idea

- **Coordinate-based tokenization instead of a vocabulary.** An OCR is described by where it is (chromosome, start, end) and how open it is (a continuous value). Any peak from any dataset can therefore be embedded without mapping to a reference peak set, and OCR length is kept. In their comparison against the cPeaks reference set, only 30–70% of peaks in retina, cortex and heart overlapped the PBMC-aligned training peaks, which is the alignment problem this design avoids.
- **Local attention plus long-range state space model.** Attention inside windows of 256 consecutive OCRs (roughly ±200 kb around a TSS, matching typical enhancer–promoter distances from Hi-C) captures local regulatory dependencies. Mamba carries information across the whole genome in linear time. Positional information comes from genomic coordinates, not sequence index.

## 3. Method

### 3.1 Overview

```text
cell × OCR matrix (QC → aggregate 10 LSI nearest neighbours → total-count normalise → log)
        │
OCR token j = ChromEmb(chr_j) + SinPos(start_j) + SinPos(end_j) + Linear(x_j)
        │   (sequence = all OCRs in genomic order, zeros included)
        ▼
× 4 hybrid encoder layers
   ├─ WPSA: split into windows of 256 OCRs, self-attention inside each window, restore
   └─ Mamba block (project 128 → 32 → back) for genome-wide context
        │
   ├─ pretraining: MLP decoder reconstructs masked OCR values (MSE)
   └─ downstream: pooled embedding → PCA (zero-shot clustering)
                  or MLP heads (annotation, ATAC → RNA prediction)
```

### 3.2 Tokenization

- Chromosome: a learnable table with 25 entries (24 chromosomes plus padding).
- Coordinates: sinusoidal embedding of the start and the end position on GRCh38, temperature 100,000.
- Accessibility: a linear projection of the scalar value.
- The four parts combine into one OCR embedding. There is no fixed vocabulary, so novel or tissue-specific OCRs are representable.

### 3.3 Pretraining

- Data: mainly the human adult and fetal chromatin accessibility atlases (1.32 million cells), plus other datasets listed in the appendix. Preprocessing removes cells with fewer than 1,000 or more than 60,000 non-zero counts, aggregates each cell with its 10 nearest neighbours in LSI space to reduce sparsity, then normalises and log-transforms.
- Masking covers both zero and non-zero entries, so the model learns the full profile rather than mostly predicting zeros. MSE on log signals is used instead of Poisson/ZINB for optimisation stability.
- 5 epochs, 80 hours on 32 A100s, effective batch size 128, AdamW with peak learning rate 5e-5.

### 3.4 Downstream use

- Zero-shot representation: pool the encoder output, then PCA to 50 dimensions.
- Annotation: projection head plus MLP, with the pretrained decoder frozen and the backbone fine-tuned.
- Cross-omics prediction: a two-layer MLP maps the representation to gene expression.
- Enhancer knockdown: set a candidate enhancer's accessibility to zero, then read off the change in predicted expression.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot cell clustering | 8 scATAC-seq datasets, 4 tissues; vs scBasset, SCALE, SCALEX, CASTLE (each trained per dataset) | Best on all tissues and metrics; average gains 17.02% ARI, 10.39% FMI, 6.72% NMI, 6.69% AMI |
| Robustness to sparsity | Downsample accessible OCRs to 10–50% | Stays stable, and the gap over baselines grows as sparsity increases |
| Batch correction | 4 tissues, scIB-style metrics; vs PeakVI, PoissonVI, SCALEX, scBasset and 5 integration methods | Better biological conservation and batch mixing in zero-shot mode |
| Cell type annotation | vs Cellcano, EpiAnno, SANGO and ChromFound from scratch | Highest accuracy and macro F1; notably better on rare PBMC types (NK, CD16+ monocytes, DCs) than Cellcano |
| ATAC → RNA prediction | 5 paired datasets; vs BABEL, CMAE, scMM, scMoGNN (DANCE defaults) | Best PCC and CCC on all 5 |
| Enhancer–gene links | K562 (141 test cells from Zhu11K), CRISPRi ground truth from Fulco | AUC 0.77 (COPZ1) and 0.61 (HNRNPA1), above BABEL and CMAE, which drop most enhancers by keeping only the top 10,000 variable OCRs |
| Ablations | PBMC subset | Removing the tokenization, WPSA or Mamba hurts; less pretraining data (0.2M, 20K cells) hurts; halving or quartering the input length hurts |

The most useful lesson is the tokenization argument: describing peaks by coordinates rather than vocabulary IDs makes a single pretrained model usable on datasets with their own peak calls, which is what makes zero-shot use possible. Caveats: the baselines in clustering and annotation are small task-specific models run with default parameters, not other scATAC foundation models. The enhancer evaluation covers only two genes. Cross-omics prediction uses a trained MLP head, so it measures transfer, not zero-shot ability.

## 5. Related work

- **[EpiAgent](epiagent.md)**: the clearest contrast. EpiAgent maps every cell onto a fixed reference cCRE vocabulary and keeps only accessible tokens as a TF-IDF-ranked sentence. ChromFound has no vocabulary, keeps zeros and continuous values, and orders tokens by genome position.
- **[GET](get.md)**: cited as the closest chromatin foundation model. GET uses motif features on pseudobulk cell types. ChromFound models individual (neighbour-aggregated) cells genome-wide without sequence motifs.
- **[scFoundation](scfoundation.md)** (xTrimoGene): ChromFound borrows its masking of both zero and non-zero entries with continuous value embeddings, carried over from genes to OCRs.
- **[EpiFoundation](epifoundation.md), [Atacformer](atacformer.md)**: contemporaneous scATAC foundation models with different answers to the long-sequence problem (peak subsets, region vocabularies).

## 6. Limitations and open questions

- Inputs are aggregated with 10 LSI nearest neighbours before modelling, so "single-cell" representations are partly metacell representations. How much the zero-shot clustering advantage depends on this smoothing (and whether baselines got the same aggregated input) is not stated clearly.
- Pretraining corpus statistics differ slightly between sections (2.64 vs 2.65 million cells collected; 1.86 vs 1.75 trillion tokens).
- Positions come only from coordinates. No DNA sequence or motif information is used, so the model cannot generalise to sequence variants or explain regulation by TF.
- The model is very small (hidden size 128, 4 layers). The paper does not report a parameter count or scaling with model size, only with data size.
- The enhancer–gene evaluation uses two genes in one cell line. Broader CRISPRi benchmarks would be needed to support the regulatory claims.
- No comparison against other scATAC foundation models (EpiAgent and others) is included.
