---
node: tGPT
status: done
filled: 2026-12-14
---

# tGPT

> Applies GPT-style next-token prediction to single cells: each cell becomes a sentence of its top-expressed genes sorted by expression, and a decoder-only Transformer pretrained on 22.3 million cells learns to predict the next gene in the ranking, yielding batch-insensitive features for clustering, trajectories and even bulk tumour samples.

| At a glance | |
|---|---|
| Architecture | Transformer decoder (causal), 8 blocks, 1024 hidden units, 16 heads |
| Input | `<s>` + gene symbols of the top 64 or 128 expressed genes in descending order + `<e>`; vocabulary of 20,706 protein-coding genes; position embedding encodes rank |
| Objective | Autoregressive language modelling over gene ranks |
| Parameters | not reported |
| Training data | 22.3 million single-cell transcriptomes |

## 1. Problem and motivation

Single-cell atlases (HCA, Human Cell Landscape, Tabula Muris and others) were accumulating tens of millions of cells across platforms and protocols, and integrating them is hampered by sparsity, noise and batch effects. Existing integration tools typically use expression levels of highly variable genes plus explicit batch labels, which are often missing. The authors saw that Transformer pretraining at scale had transformed vision and language but had not been studied for single-cell transcriptomes, and set out to test whether a simple generative pretraining paradigm could produce useful, batch-robust cell representations.

## 2. Core idea

- **Ranks instead of values.** A cell is represented by the identities of its most highly expressed genes, in order. Rank-based representations had been shown to be insensitive to batch effects and normalisation, so the model never sees absolute expression and needs no batch information.
- **Next-gene prediction.** Treat the ranked list as text and maximise the likelihood of each gene given the genes ranked above it. To predict which gene comes next, the model must learn which genes co-occur at high expression in which cellular contexts; the hidden states then serve as cell features.

The framing is the GPT counterpart to masked-language-model approaches; the authors note that their own earlier rank-based model used masked language modelling, while tGPT switches to autoregressive modelling and extends evaluation to bulk tissues.

## 3. Method

### 3.1 Overview

```text
cell expression → sort genes descending → keep top 64 / 128
        │
[<s>, G1, G2, ..., Gk, <e>]   (pad / truncate)
        │  gene embedding + rank position embedding
        ▼
8 × causal Transformer decoder blocks (1024-d, 16 heads)
        │
        ├─ softmax over 20,706 genes: predict G_{i+1} from G_1..G_i
        └─ hidden states averaged over gene tokens → cell feature
               → kNN graph / Leiden / UMAP / diffusion pseudotime
```

### 3.2 Input and architecture

Mitochondrial and ribosomal genes are discarded, genes are sorted by expression, and the sequence is wrapped in start and end tokens, then padded or truncated to a fixed length (64 or 128 evaluated). The embedding layer adds a learned position encoding to the gene token embedding, so position directly encodes rank. The decoder uses standard masked (causal) self-attention. For downstream use, the released code averages the last hidden states over gene tokens to obtain a cell vector; the paper also extracts features from each of the 8 layers.

### 3.3 Training

Pretraining used batch size 64 for 100 epochs, Adam (β1 = 0.9, β2 = 0.95, weight decay 0.01, learning rate 0.003) with a 4-epoch warm-up and cosine decay, on 8 A100 40 GB GPUs. There is no fine-tuning stage in the paper: all evaluations use frozen features.

### 3.4 Attention-derived features

Beyond embeddings, the authors compute per-head attention entropy and gradient-based head importance scores, and per-gene attribution scores. These are aggregated per cell type or per patient and used for interpretation and clinical association analyses.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Batch effect | HCA immune census, kBET vs. ComBat, MNN, Harmony, Seurat, BBKNN, Scanorama, Pegasus, scVI, scArches, iMAP, DESC | kBET acceptance 0.87, comparable to batch-correction methods despite using no batch labels |
| Clustering | HCA (282,558), HCL (586,135), Tabula Muris (54,862), Macaque Retina (124,965), plus bulk GTEx and TCGA; Leiden with grid search | NMI 0.75 (HCA) to 0.90 (GTEx); ARI 0.53 (HCL) to 0.84 (Tabula Muris); FMI 0.55 (HCL) to 0.85 (Tabula Muris); comparable to Scanpy, Pegasus, scVI |
| Robustness | Top 62 vs. 126 genes; features from different layers | Comparable across gene counts and layers; all transformer layers better than the embedding layer |
| Trajectories | Diffusion pseudotime on HCA and HCL | Recovers HSC → erythroid/DC/monocyte, naive → cytotoxic T/NK, pro-B → plasma/memory B branches |
| Bulk tumours | TCGA (33 cancer types), urothelial carcinoma ICB trial (298 patients) | Attention-head entropy associated with TMB, TP53 mutation, HRD, genome doubling and survival; entropy and importance differ between responders (CR/PR) and non-responders (SD/PD) |

The key takeaway is that a rank-only autoregressive model trained on a very large corpus produces features roughly on par with standard pipelines, without any batch information. But the evaluation is unsupervised throughout: clustering numbers are best-of-grid-search for every method, the model is "comparable" rather than better than scVI or Scanpy, and the bulk-tissue associations are correlational analyses of attention statistics rather than predictive benchmarks.

## 5. Related work

- **[GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)**: tGPT is a direct application of the GPT language-modelling objective and decoder architecture to ranked gene lists.
- **[Geneformer](geneformer.md)**: closest relative; also tokenises a cell as a rank-ordered gene list, but uses a BERT-style encoder with masked prediction and normalises each gene's expression by its corpus-wide median before ranking. Geneformer emphasises fine-tuning for network biology, whereas tGPT relies on frozen features.
- **[scBERT](scbert.md)**: earlier masked-language-model approach that keeps all genes with binned values; tGPT discards values entirely and keeps only the top genes.
- **[scGPT](scgpt.md)**: despite the name, scGPT uses value-aware gene tokens with a masked-attention generative objective rather than plain next-token prediction over ranks.

## 6. Limitations and open questions

- The authors acknowledge that using only the top 64 or 128 genes loses information in lowly expressed genes, and that ranks discard fold changes.
- The composition of the 22.3-million-cell corpus is only given in a supplementary table, and the parameter count is not stated in the text.
- No supervised downstream tasks (annotation, perturbation prediction) are evaluated, so it is unclear how tGPT features compare with fine-tuned encoders.
- The autoregressive objective imposes a strict order on genes with nearly equal expression; how ties and the noisy lower ranks affect learning is not discussed.
- Applying a model trained on single cells to bulk RNA-seq relies on the rank representation being comparable across modalities; this is shown only through clustering and association analyses.
