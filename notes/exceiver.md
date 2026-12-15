---
node: Exceiver
status: done
filled: 2026-12-14
---

# Exceiver

> An early single-cell "expression language model" that uses Perceiver IO to encode all ~19,000 protein-coding genes of a cell through a small latent array, pretrained by regressing the values of masked genes (discrete noise masking) on Tabula Sapiens.

| At a glance | |
|---|---|
| Architecture | Perceiver IO: cross-attention encoder → latent self-attention → cross-attention decoder |
| Input | Learnable gene-identity embeddings scaled by normalised expression; zero-expressed genes masked out of attention; optional class token |
| Objective | Discrete noise masking (MSE on masked genes' expression) + optional auxiliary tissue classification |
| Parameters | not reported |
| Training data | Tabula Sapiens, ~500,000 cells from 24 organs of 15 donors; 19,067 protein-coding genes |

## 1. Problem and motivation

The authors frame gene regulation as something like a language: genes carry context-dependent meaning, and the field lacks physical maps of mammalian regulatory circuitry. Pretrained models in NLP, vision and proteins share three ingredients (large unlabelled data, a masking-style self-supervised task, attention over features), and the paper asks whether the same recipe applied to scRNA-seq can implicitly learn expression dependencies that reflect regulatory logic and then transfer to new datasets and tasks. Two obstacles distinguish expression data from text: a cell is a set of ~20,000 genes (too long for quadratic self-attention), and features are continuous counts with heavy technical dropout rather than discrete word identities.

## 2. Core idea

- **Perceiver IO for long inputs.** Cross-attention projects the full gene set into a small latent array, where self-attention is cheap; a second cross-attention decodes from the latent space for whichever genes are queried. Cost is linear in the number of genes, so all protein-coding genes can be used without gene selection.
- **Value-scaled gene embeddings, no positions.** Each gene has one global embedding; the input token is that embedding multiplied by the gene's (normalised, shifted) expression. Genes are treated as an unordered set.
- **Ignore zeros as an artefact.** Because zeros may be dropout rather than true absence, attention is masked at zero-expression positions so the model does not learn from them.
- **Discrete noise masking (DNM).** A fraction of genes are replaced by a mask embedding with a noised expression value (the feature mean in the experiments); the decoder is queried with those genes and regresses their true values. Pretraining is therefore regression, not classification over bins.

## 3. Method

### 3.1 Overview

```text
cell: {gene_i : x_i}  (19,067 protein-coding genes, zeros masked from attention)
   │  token_i = gene_emb_i × x_i      (masked genes: mask_emb × noised value)
   │  [+ optional CLS token]
   ▼
cross-attention encoder  ──►  latent array (self-attention "process" blocks)
                                     │
   queries: unscaled embeddings of masked genes (+ CLS)
                                     ▼
                         cross-attention decoder
                                     │
             MLP → predicted expression of masked genes   (MSE)
             MLP on CLS output → tissue logits            (CE, auxiliary)
```

### 3.2 Input representation and preprocessing

Counts are DecontX-corrected for ambient RNA, normalised to 1e4 per cell, log-transformed, Z-scored per dataset, then shifted to mean 1 so that the unscaled gene embedding corresponds to average expression. Missing genes in a new dataset are filled with zero. Decoder queries reuse the unscaled gene embeddings, acting as a residual path for gene identity.

### 3.3 Pretraining

The number of masked genes per cell is fixed at 15% of the dataset's median number of detected genes; cells with fewer detected genes than twice that number are removed, so at most half of a cell's observed genes are masked. Pretraining on Tabula Sapiens (70/30 split) combined DNM with tissue identity as the auxiliary classification task. On validation, the model reached an explained variance of about 0.73 for masked expression and a tissue classification accuracy of 0.61.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Cell embedding structure | k-means on latent vs. original sample embeddings, AMI with Tabula Sapiens labels | AMI rose for tissue (0.25 → 0.42), donor (0.08 → 0.16) and compartment (0.07 → 0.44); dropped for fine-grained cell ontology (0.56 → 0.43) |
| Gene embedding structure | Leiden clusters of gene embeddings tested against STRING | 39/59 clusters (66%) enriched for interactions; e.g. a muscle-function cluster and a ribosomal-gene cluster |
| Transfer to new dataset | Bi et al. renal cell carcinoma ICB data (~35,000 cells), DNM only, 5 seeds | Pretrained models started at EV 0.52 and reached 0.94 in under 10 epochs; from-scratch models reached 0.73 after ~350 epochs |
| Drug response prediction | MIX-Seq post-treatment profiles → GDSC AUC, per drug | Pretrained beat baseline for dabrafenib (EV 0.49 vs. −0.46) and trametinib (0.14 vs. −0.21), p = 0.008; no meaningful signal for navitoclax, taselisib, bortezomib, gemcitabine with either model |

The finding worth remembering is that pretraining sped up and improved convergence on an unseen disease dataset, an early piece of evidence for transfer in single-cell transformers. Caution: this is a short workshop paper; the clustering comparison is against raw PCA embeddings only, the tissue clustering gain is partly expected because tissue was the auxiliary label, and the drug-response task worked for only two of six drugs with no non-Exceiver baselines.

## 5. Related work

- **[Perceiver IO](https://arxiv.org/abs/2107.14795)**: Exceiver reuses its architecture directly; the contribution is the single-cell input encoding, zero masking and DNM.
- **[scBERT](scbert.md)**: contemporaneous attempt to model all genes, but with Performer linear attention, binned expression tokens and classification-style masked prediction; Exceiver instead scales gene embeddings by continuous values and regresses them.
- **[xTrimoGene](xtrimogene.md)** / **[scFoundation](scfoundation.md)**: share the idea of excluding zero-expressed genes from the expensive encoder and decoding masked values by regression, at far larger scale.
- **[scGPT](scgpt.md)**: later model that also scales up value-aware gene tokens, but with standard attention over a subset of genes.

## 6. Limitations and open questions

- Model size, latent array dimensions and training hyperparameters are not reported in the text, so the scale cannot be compared with later models.
- Masking zeros removes dropout bias but also means the model never learns about genuinely silent genes; how this affects tasks that depend on absence of expression is not studied.
- The noise for masked positions is just the feature mean; the paper suggests other distributions but does not explore them.
- Evaluation is limited (one transfer dataset, one downstream task, AMI on Tabula Sapiens itself) and lacks comparisons with other single-cell methods such as scVI.
- Fine-grained cell ontology clustering got worse than the raw data, suggesting the latent space (shaped by the tissue auxiliary loss) is coarse.
