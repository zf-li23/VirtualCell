---
node: scELMo
status: done
filled: 2026-12-14
---

# scELMo

> Let an LLM (GPT-3.5) write a functional description of every gene, protein or cell type, embed those descriptions, and combine them with expression profiles either directly (zero-shot cell embeddings) or as prior knowledge inside light task-specific models (fine-tuning), as a cheap alternative to pretraining single-cell foundation models.

| At a glance | |
|---|---|
| Architecture | No pretrained single-cell model; GPT-3.5 generates text descriptions and their embeddings; downstream uses matrix pooling, a small contrastive MLP adaptor, or plug-ins to CINEMA-OT / CPA / GEARS |
| Input | Normalised expression (scRNA-seq, CITE-seq, CyTOF) plus LLM-written descriptions of features (genes, proteins) and optionally of cell-level metadata (cell types) |
| Objective | Zero-shot: none. Fine-tuning: classification loss + contrastive loss (λ = 100) for annotation and disease-state models; original objectives of CPA / GEARS / CINEMA-OT for perturbation tasks |
| Parameters | no training of a single-cell model (uses GPT-3.5 descriptions and embeddings; optional small contrastive MLP adaptor) |
| Training data | No pretraining corpus; embeddings for genes under both NCBI and Ensembl identifiers; one A5000 GPU for fine-tuning; analysis of about 1M cells needs about 70 GB RAM |

## 1. Problem and motivation

Pretrained single-cell foundation models (scGPT, Geneformer, scFoundation) are expensive to train and fine-tune, sensitive to preprocessing and gene selection, and benchmark studies question how much they help. GenePT showed that LLM embeddings of NCBI gene summaries already work well, but it depends on the coverage of NCBI text, GenePT-s suffers from sparse data that makes ranks unreliable and from OpenAI API limits, and it cannot use cell-level metadata such as cell types. scELMo generalises the recipe: let the LLM itself write the descriptions, add cell-level embeddings, and provide a fine-tuning path for harder tasks.

## 2. Core idea

An LLM can serve as both a knowledge source (summarise what a feature does) and an encoder (embed that summary). The resulting feature embedding matrix acts as a fixed, knowledge-rich projection of expression space: multiplying the expression matrix by it maps every cell into the LLM embedding space without any training. The key change from GenePT is the pooling: an expression-weighted average (each row divided by its sum, "wa") rather than a plain arithmetic average ("aa"), so that both expression magnitude and gene function shape the cell vector. For tasks where this fixed projection is not enough (batch-heterogeneous annotation, disease modelling, perturbation), the embeddings are fed as priors into small or existing task-specific models.

## 3. Method

### 3.1 Overview

```text
feature names / cell-type names ─ prompt ─► GPT-3.5 description ─► GPT-3.5 embedding
     e_f (m features × t)                          e_c (per cell, from metadata, optional)
expression X (n × m) ─► AVG(X) · e_f (+ e_c) ─► cell embeddings e_cells (n × t)
 zero-shot ("ice"):   e_cells ─► clustering / batch correction / kNN annotation (k = 10)
 fine-tuning ("fire"): X, e_f, e_c ─► task adaptor
     · contrastive MLP ─► cell type / disease state ─► in silico gene deletion: Δcos(disease, control)
     · CINEMA-OT input, CPA latent add-on, GEARS gene-embedding add-on ─► perturbation analysis
```

### 3.2 Choosing the LLM and description quality

Candidate LLMs (GPT-2, GPT-3.5, GPT-4, LLaMA-2 70B, Mistral, BioGPT, Claude 2, Bard) were asked to describe 20 random genes and 20 proteins; outputs were scored against NCBI and GeneCards with BLEU and a single human expert. GPT-3.5 and GPT-4 were most accurate, but GPT-4 was slower and sometimes ignored the format, so GPT-3.5 became the default. MetaPrompt and chain-of-thought prompts did not help. Embeddings of repeated GPT-3.5 answers for the same gene had cosine similarity above 0.9, versus 0.74 to 0.84 between different genes.

### 3.3 Zero-shot and fine-tuning modes

Zero-shot cell embeddings are AVG(X)·e_f, optionally plus a cell-type embedding; GenePT corresponds to using NCBI text and arithmetic averaging. The fine-tuning adaptor is a ReLU MLP trained with cross-entropy plus a contrastive term on combined expression and gene embeddings; its output embeddings are classified with kNN. For in silico treatment, a disease-versus-control classifier is trained, then each top differentially expressed gene is set to zero; if the cosine similarity between mean disease and control embeddings increases by more than 1e-4, the gene is a candidate target. For perturbation, scELMo cell embeddings replace PCA input in CINEMA-OT, are added as a learnable branch to CPA's latent space, or are added to GEARS gene embeddings, without changing those models' training procedures.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Gene embedding sanity check | kNN (k = 10) on Geneformer functional gene classes, 80/20 split | Accuracy 0.931 |
| Clustering | Four scRNA-seq datasets; NMI / ARI / ASW | wa beats aa; wa beats SC3 and scVI on 3 of 4 datasets and beats GenePT embeddings; adding GPT-3.5 cell-type embeddings pushes scores close to 1 (uses the labels) |
| Batch correction | Two CITE-seq datasets; CITE-seq + CyTOF; scIB S_batch / S_bio | wa reduces batch effect while keeping biology; aa does not; MARIO stronger on CITE-seq + CyTOF but not on CITE-seq + CITE-seq; also better than GenePT on atlas-scale scRNA-seq (supplement) |
| Cell type annotation | hPancreas, PBMC (held-out batch), Aorta; accuracy / F1 | Zero-shot kNN on GPT-3.5 embeddings is strong on hPancreas (accuracy about 0.93, similar to GenePT-w) but weak on batch-heterogeneous PBMC; direct GPT-2 / GPT-4 queries on ranked gene lists score 0; the fine-tuned adaptor is comparable to fine-tuned scGPT and Geneformer at much lower compute |
| In silico treatment | Cardiomyopathy (HCM / DCM), ascending aortic aneurysm (3 states) | 2 DCM and 4 HCM candidate genes (including ANKRD1, NPPB, GSN, which have literature support); MT-ATP6 recurring across aneurysm states |
| Perturbation | CINEMA-OT (causal factors), CPA (chemical, 2 datasets), GEARS (Dixit, Norman, Adamson, Replogle) | Improves CINEMA-OT separation when cell-type embeddings are added; CPA R² improves significantly on Openproblems (e.g. GPT-3.5 aa vs default p = 7e-11); GEARS PCC improvement across the four datasets is significant (p = 0.027) |

The main takeaway is breadth rather than a single headline number: a fixed LLM-derived projection gives useful zero-shot embeddings for clustering and integration, and the same embeddings slot into existing perturbation models with modest but statistically significant gains. Caveats: the annotation table includes a control that fine-tunes the adaptor with random gene embeddings, and as far as I can read the extracted table it scores close to the GPT-3.5 version on several datasets, which suggests much of the fine-tuned performance comes from the adaptor and expression rather than the LLM knowledge. Hallucination evaluation uses only 20 genes and 20 proteins with one human rater. Using cell-type embeddings in clustering leaks the labels being evaluated.

## 5. Related work

- **[GenePT](genept.md)**: the direct predecessor (shared co-author); scELMo treats GenePT-w as a special case (NCBI text + arithmetic average) and adds LLM-written descriptions, weighted averaging, cell-level embeddings and a fine-tuning framework.
- **[CELLama](cellama.md)**: a contemporaneous text-embedding approach that instead turns each cell into a sentence and fine-tunes an open sentence-transformer, avoiding closed APIs.
- **[GEARS](https://www.nature.com/articles/s41587-023-01905-6) / [CPA](https://doi.org/10.15252/msb.202211517) / [CINEMA-OT](https://www.nature.com/articles/s41592-023-02040-5)**: existing perturbation models that scELMo augments rather than replaces; this plug-in use of LLM gene embeddings is the paper's distinctive contribution compared with GenePT.

## 6. Limitations and open questions

- Gene descriptions and embeddings come from a closed, versioned commercial model; reproducibility depends on API availability.
- LLMs know little about recently characterised genes, which limits use for rare or under-studied biology (authors' limitation).
- Feature sets with very many features (GWAS variants, scATAC peaks) are hard to describe in text (authors' limitation).
- The random-embedding control in fine-tuning and the label leakage from cell-type embeddings make it hard to isolate how much the LLM knowledge contributes; Table 1 is partly garbled in the extracted text, so exact per-dataset numbers were not verified.
- The 1e-4 cosine-change threshold for therapeutic target calls is heuristic, and candidates are supported only by literature and enrichment analysis.
