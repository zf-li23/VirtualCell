---
node: TranscriptFormer
status: done
filled: 2026-12-14
---

# TranscriptFormer

> A generative, autoregressive cell model that predicts genes one by one (which gene next, then its count) over ESM-2 protein-embedded gene tokens. Trained on up to 112M cells from 12 species spanning about 1.53 billion years of evolution, it gives cross-species cell embeddings and can be "prompted" for gene–gene relationships.

| At a glance | |
|---|---|
| Architecture | 12-layer transformer with causal masking and expression-aware attention (counts enter as attention biases); gene head + count head |
| Input | "Bag of transcripts": ESM-2 embeddings of expressed genes with their raw counts, plus an assay-technology token |
| Objective | Autoregressive joint likelihood: cross-entropy over the next gene identity + zero-truncated Poisson NLL over its count |
| Parameters | 302M active inference parameters in each of the three variants |
| Training data | TF-Metazoa: 112M cells, 12 species; TF-Exemplar: 110M cells, human + 4 model organisms; TF-Sapiens: 57M human cells; trained for about 3.5T tokens |

## 1. Problem and motivation

Cross-species comparison of single-cell data normally depends on orthologous genes, which become scarce as evolutionary distance grows. Most single-cell foundation models are trained on human data, or human plus mouse, and most are not generative and need fine-tuning per task. [UCE](uce.md) showed that protein-embedded gene tokens make embeddings species-agnostic, but it was trained on eight mostly vertebrate species and only yields embeddings, with no likelihood that can be queried.

The authors wanted to test whether pretraining across a much broader slice of the tree of life (vertebrates, invertebrates, a fungus and a protist) teaches conserved transcriptional "grammar", and whether a generative formulation turns the model into a queryable "virtual instrument".

## 2. Core idea

- **Species-agnostic tokens.** Like UCE, each gene is represented by the ESM-2 embedding of its protein, so no orthology mapping is needed and genes of unseen species can be embedded.
- **Generative joint model of genes and counts.** A cell is a sequence in which, at each step, the model picks the next gene from a categorical distribution conditioned on the genes so far, then draws its count from a zero-truncated Poisson. Expression is used as data to model, not only as an input feature.
- **Expression-aware attention.** Counts are injected as bias terms in self-attention, so highly expressed genes weigh more in context.
- **Controlled evolutionary-breadth experiment.** Three variants share architecture and a fixed number of training cells, differing only in species composition, which lets the paper ask whether phylogenetic diversity helps or dilutes performance.

Because the model defines a probability distribution, it can be queried directly: conditioning on a transcription factor or on a set of marker genes and reading off conditional probabilities gives hypotheses about regulatory relationships without any extra training.

## 3. Method

### 3.1 Overview

```text
cell (raw counts) ─► expressed genes g1..gn with counts c1..cn ─► ESM-2 embedding per gene  + assay token
                                         │
                 12-layer causal transformer, attention bias from counts
                         │                          │
            gene head: P(g_{t+1} | g_≤t)   count head: ZT-Poisson(c_{t+1} | ...)
                         │
   outputs: cell embedding (mean of outputs) │ contextualized gene embeddings (CGE)
            │ conditional probabilities for prompting (PMI between a TF and other genes)
```

### 3.2 Embeddings and prompting

- **Cell embedding**: the mean of the transformer outputs, evaluated with linear probes (logistic regression with k-fold CV) and, for cross-species transfer, with kNN reference mapping.
- **Contextualized gene embeddings (CGE)**: per-gene outputs conditioned on the preceding genes. Identical ESM-2 inputs end up clustering by cell type, then by tissue and donor.
- **Prompting**: pointwise conditional mutual information between a transcription factor and every other gene identifies associated genes. Conditioning on cell-type marker sets gives cell-type-specific TF expression probabilities.

### 3.3 Training

Data come mainly from CELLxGENE for human and mouse, plus organism-specific atlases, with genes mapped to Ensembl IDs and minimal filtering. Low-resource species are upweighted. The main text mentions a baseline, ESM2-CE, which averages the same ESM-2 gene embeddings with no generative training, to isolate what transcriptomic pretraining adds. The order of genes in the cell sentence is not described in the main text.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Unseen-species cell typing | Atlases of mouse lemur, tropical clawed frog, sea lamprey, stony coral; linear probe macro F1 | Both multispecies variants above 0.65 even for stony coral (about 685 Myr from human), while UCE was at or below 0.5 for distant species; average F1 0.778 (TF-Metazoa) and 0.770 (TF-Exemplar) vs 0.701 for UCE |
| Cross-species transfer | Spermatogenesis across 9 vertebrates, kNN mapping | Species-average F1 0.480 for TF-Exemplar vs 0.377 for UCE; chicken→mammal 0.448 vs 0.251; 91% better than ESM2-CE |
| Cross-species transfer | Primate dorsolateral prefrontal cortex | 0.744 (TF-Exemplar) and 0.712 (TF-Metazoa) vs 0.55 for UCE |
| Perturbation-state transfer | LPS vs control in phagocytes from mouse, rat, rabbit and pig | F1 0.925 (TF-Exemplar), 0.880 (TF-Metazoa), 0.740 (UCE), 0.580 (ESM2-CE) |
| Human cell typing | Held-out Tabula Sapiens 2.0, 26 tissues, against AIDO.Cell, scGPT, UCE, Geneformer, scVI and GeneCompass | 0.910 (TF-Exemplar), 0.907 (TF-Metazoa), 0.906 (TF-Sapiens), tied with UCE (0.906); near saturation |
| Disease state | SARS-CoV-2 infection; glioblastoma tumour vs normal | SARS-CoV-2: 0.859 (TF-Sapiens) vs 0.805 (UCE), 0.798 (scGPT), 0.797 (Geneformer); glioblastoma: TF variants and scVI at 0.88–0.91 |
| Drug response detection | Tahoe-100M sample, 95 drugs, control vs treated | Mean AUC 0.879 (TF-Sapiens) vs 0.779 (UCE), 0.774 (scGPT), 0.709 (scVI) |
| Emergent structure | Species-level embedding similarity vs divergence time | Spearman r = −0.705, while ESM2-CE shows no correlation (r = −0.059) |
| Prompting | TF–gene PMI checked against STRING v12 | Strong enrichment, e.g. FOXM1 with 105 hits vs 4.1 expected and E2F8 with 87 vs 2.0 |

The cleanest finding is the controlled one. At matched cell counts, adding phylogenetic diversity improved cross-species generalisation without hurting human cell typing, while the human-only model was best on human disease tasks. The choice of variant should therefore follow the application. Some cautions: human cell typing is saturated, so differences there are tiny; the strongest cross-species comparisons are mostly against UCE and the authors' own ESM2-CE; and much of the evidence for emergent structure and prompting is qualitative (enrichment against STRING, heatmap resemblance). The yeast-to-animal progenitor mapping is explicitly flagged by the authors as uncertain.

## 5. Related work

- **[UCE](uce.md)**: the direct ancestor of the gene representation (ESM-2 protein tokens) and the main baseline. TranscriptFormer adds a generative gene-and-count likelihood, expression-aware attention, and a much broader species range.
- **[SATURN](saturn.md)**: the first model in this line to tie cross-species integration to protein language model embeddings, but per task and label-guided.
- **[scGPT](scgpt.md)**: also autoregressive or generative in spirit, but over human gene IDs with binned values. TranscriptFormer models raw counts with a Poisson likelihood and uses protein tokens.
- **[GeneCompass](genecompass.md)**: a human–mouse knowledge-informed model, compared on in-distribution species.

## 6. Limitations and open questions

- The authors state it is not designed for zero-shot perturbation prediction and that batch effects are not handled in a unified way.
- Because cell sentences are causal, gene order matters, but the main text does not say how expressed genes are ordered. Context length, attention-bias details and the exact architecture are deferred to the supplement, which I did not read.
- Evaluation is almost entirely linear probes and kNN on frozen embeddings. Fine-tuned comparisons and integration metrics are not the focus.
- Prompting results are validated only by database enrichment. Their causal meaning, PMI being a co-occurrence measure, is not tested experimentally.
- The repository reports a large share of non-trainable parameters (frozen ESM-2 embeddings over a vocabulary of about 247k genes for TF-Metazoa), so the memory cost grows with species coverage.
