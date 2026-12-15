---
node: scMulan
status: done
filled: 2026-12-14
---

# scMulan

> A GPT-style decoder that writes each cell as a "c-sentence" of (entity, value) words mixing expressed genes, metadata terms and a task prompt, so that one pretrained model can annotate cell types, embed cells for integration and generate cells from metadata conditions zero-shot.

| At a glance | |
|---|---|
| Architecture | Decoder-only transformer (minGPT-based) without positional encoding; entity and value embeddings summed; entity prediction head + value prediction head |
| Input | c-sentence: (gene, expression) pairs for expressed genes, (metadata term, 0) such as organ, region, cell type, and a task word like `<cell type annotation>` or `<cell generation>` |
| Objective | Predict the *set* of entities not yet seen at each position (cross-entropy over the vocabulary) + MSE regression of their values |
| Parameters | 368M |
| Training data | hECA-10M: over 10M human cells from heart, brain, lung, liver, bone marrow, blood and thymus, 42,117 genes, with organ, region, age, sex, technology and cell type metadata |

## 1. Problem and motivation

scBERT, Geneformer, scGPT and scFoundation learn by masked expression prediction and are then used as encoders, usually with fine-tuning; their zero-shot ability was weak. They also concentrate on "microscopic" gene–gene regulation and largely ignore the "macroscopic" metadata (tissue, region, donor, cell type) that comes with atlas data. The authors wanted a single model that learns both and can switch between tasks by prompting, as multitask LLMs such as GPT and T5 do.

## 2. Core idea

1. **Cells, metadata and tasks in one vocabulary.** Every word is a tuple (entity, value). Gene words carry expression values; metadata, task and special words (such as the end marker `#E#`) have value 0. Entities are natural-language terms ("Heart", "T cell", "CD3D"). Annotation, metadata prediction and generation then all become "continue this c-sentence".
2. **Set prediction instead of next-token prediction.** Since genes have no order, at each position the model is trained to predict the whole set of entities that have not yet appeared, conditioned on the entities and values so far. Genes are shuffled during training, and positional encodings are removed, to reduce order dependence. Values of the predicted entities are regressed by a separate head.

## 3. Method

### 3.1 Overview

```text
c-sentence (shuffled):
 (Heart,0) (Cardiomyocyte,0) (A2M,0.2) (ZNF385B,0.6) ... (<task>,0)
   │  entity embedding + value embedding (no positional encoding)
   ▼
decoder-only transformer (causal)
   ├── entity head: distribution over not-yet-seen entities (genes / metadata / #E#)
   └── value head: expression value of the predicted gene
   ▼
inference: sample one entity per step (+ its value) until #E#
cell embedding = final-layer hidden state with the annotation prompt
```

### 3.2 Pretraining tasks

All three are cast as generation from a partial c-sentence plus a task word:

- **Conditional cell generation**: given any combination of metadata (tissue, cell type, age, technology) and some genes with values, generate the remaining genes and values until `#E#`.
- **Hierarchical cell type annotation**: given genes, generate both coarse-grained and fine-grained cell type terms.
- **Other metadata prediction**: demonstrated with organ and organ-region prediction.

The loss is the set-prediction negative log-likelihood plus λ times the MSE of the value head, both sharing the transformer's hidden states.

### 3.3 Using the model

- Zero-shot annotation: feed the cell's gene words followed by `<cell type annotation>` and read the generated fine-grained cell type.
- Integration: take the final-layer hidden representation with the same prompt as a cell embedding, without fine-tuning.
- Generation: give an organ–cell type pair with `<cell generation>` and sample genes step by step.
- Fine-tuning: continue training on new labelled data in the same format.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot annotation | AHCA bone marrow (~3k cells), Simonson2023 heart (60,345 cells, 8 samples), Suo2022 fetal liver (~140k cells, 14 donors); labels mapped to hECA terms | Weighted F1 0.937 / 0.934 / 0.894, vs fine-tuned scGPT 0.740 / 0.898 / 0.830, fine-tuned Geneformer 0.796 / 0.635 / 0.760, CellTypist 0.665 / 0.895 / 0.420 |
| Fine-tuned annotation on a new tissue | Intestine_HCL_55k (24 cell types), 20–100% of training cells | With 40% of data comparable to baselines trained on 100%, better from 60%; macro-F1 rose from 0.66 to nearly 0.80, vs 0.25 without fine-tuning |
| Zero-shot integration | COVID-19 (274,346 cells, 18 batches); scIB lung (32,472 cells, 16 donors) | Best AvgBIO on COVID-19, ahead of fine-tuned scGPT, scANVI, scVI; on lung behind fine-tuned scGPT and scANVI; avoids about 10 hours of scGPT fine-tuning |
| Conditional generation | 18,000 cells for 140 organ–cell type pairs in six organs | Generated cells co-embed with real cells by organ and type; mean gene expression matches, but generated cells are sparser |
| Interpretation | Saliency genes for annotation | Recovers known markers (ACTA2, MYH11 in smooth muscle; DCN in fibroblasts; CD79A in B cells) |

The memorable result is that a metadata-aware generative model, prompted directly, beat encoder models that had been fine-tuned for annotation. That comparison has an important caveat: scGPT, Geneformer and CellTypist were trained on a subsample of hECA-10M with the same label vocabulary, and test labels were manually mapped onto hECA cell types; scMulan's annotation space is closed to the organs and cell types in its pretraining data. Misannotations concentrated on cell types absent from the corpus (secretory cells in bone marrow, endocardial cells in heart), and zero-shot macro-F1 on the unseen intestine was only 0.25.

## 5. Related work

- **[scGPT](scgpt.md)**: the main baseline and closest relative; both use generative transformers over gene tokens with value embeddings. scGPT generates expression for given genes (masked-style), whereas scMulan generates which genes appear and adds metadata and task words to the vocabulary so that tasks can be selected by prompts.
- **[scFoundation](scfoundation.md)**: the same group's earlier masked-modelling foundation model, which scMulan explicitly positions itself against.
- **[Cell2Sentence](cell2sentence.md)**: also turns cells into sentences and generates with a decoder, but uses rank-ordered gene names in plain text for an off-the-shelf LLM, without expression values.

## 6. Limitations and open questions

- Zero-shot annotation is limited to the cell types and seven organs in hECA-10M; new tissues need fine-tuning.
- The paper does not specify how expression values are normalised or discretised for the value embedding, the maximum sentence length, or the layer and width configuration (details are deferred to supplementary material not in the available text). The released inference code bins each cell's expression into a small number of equal-width levels relative to that cell's maximum, but whether pretraining used the same scheme is not confirmed in the paper.
- Generated cells are sparser than real ones, which the authors attribute to stopping the c-sentence too early; there is no evaluation of generated data for downstream use (augmentation, perturbation).
- Treating generation as sampling one gene per step makes whole-transcriptome generation slow and the output length variable; generation speed is not reported.
- Integration evaluation covers two datasets, and on lung scMulan trails fine-tuned scGPT and scANVI.
- Perturbation and drug-response simulation are mentioned only as future directions.
