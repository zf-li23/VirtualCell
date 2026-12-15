---
node: EpiAgent
status: done
filled: 2026-12-14
---

# EpiAgent

> A foundation model for scATAC-seq that turns each cell into a "cell sentence" of its accessible cCREs ranked by TF-IDF, pretrains a bidirectional Transformer on about 5 million cells with a cell–cCRE alignment task and signal reconstruction, and then serves feature extraction, annotation, imputation, integration, perturbation prediction and in silico cCRE knockout from one backbone.

| At a glance | |
|---|---|
| Architecture | Embedding module (~698M parameters) + 18-layer bidirectional Transformer encoder (512-d, 8 heads, FlashAttention v2; ~57M) + single-layer signal decoder (~695M); ~1.4B parameters in total |
| Input | Cell sentence: [CLS], indices of the cell's accessible cCREs in a fixed vocabulary of 1,355,445 human cCREs sorted by TF-IDF value, [SEP]; cCRE embedding + rank embedding; up to 8,192 tokens |
| Objective | Cell–cCRE alignment (CCA) and signal reconstruction (SR); replaced language modelling (RLM) as a warm-up in the first two epochs |
| Parameters | ~1.4B in total (embedding ~698M, encoder ~57M, signal decoder ~695M) |
| Training data | Human-scATAC-Corpus: ~5 million cells, >35 billion tokens, 31 tissues (27 curated datasets plus 30 10x PBMC samples); 12 pretraining epochs |

## 1. Problem and motivation

scATAC-seq data have a huge number of candidate cis-regulatory elements (cCREs), extreme sparsity and nearly binary values. The authors name four weaknesses of existing methods: most are confined to a single task; they do not exploit the heterogeneity in large datasets and need retraining for each new dataset; their cell-by-cCRE matrix input requires prior filtering that discards many accessible cCREs; and key questions, such as predicting responses to stimulation or genetic perturbation and simulating cCRE knockouts, were left unaddressed.

Transcriptomic foundation models (Geneformer, scGPT, scFoundation, GeneCompass) suggested a way forward, but two obstacles block a direct transfer: only a few cCREs are accessible per cell and their values are almost binary, which makes it hard to define a cell sentence; and cCREs have no natural order, so masked or generative language modelling fits poorly.

## 2. Core idea

- **Cell sentences over a universal cCRE vocabulary.** All data are mapped onto one fixed cCRE set, so every dataset shares a vocabulary. Each cell keeps only its accessible cCREs, ordered by TF-IDF so that cCREs rare across the corpus come first. A million-dimensional sparse vector becomes a short sequence of indices, and no feature filtering is needed. This mirrors Geneformer's rank value encoding, with TF-IDF in place of median-normalised expression.
- **Pretraining tasks that suit binary, unordered tokens.** The authors argue that masked language modelling fits badly: whether a cCRE is accessible matters more than its exact score, and a softmax over 1.36 million cCREs converges slowly and tends to collapse. Instead, CCA asks whether a given cCRE is accessible in the cell, judged from the cell embedding, and SR reconstructs the full binary profile from the cell embedding. Both tie the [CLS] embedding directly to accessibility, while bidirectional attention learns co-accessibility, which the authors read as chromatin-level regulatory networks.
- **Conditions as added embeddings.** A perturbation token, a GNN-derived gene perturbation embedding or a batch token is added to the [CLS] input embedding, so the same backbone predicts post-perturbation states or produces batch-corrected embeddings. Because a cell is a set of indices, a cCRE knockout is simply deleting a token.

## 3. Method

### 3.1 Overview

```text
fragments / peak matrices ──map to fixed cCRE set (1,355,445)──> cell × cCRE counts
        │ TF-IDF over Human-scATAC-Corpus; keep non-zero cCREs; sort descending
        ▼
cell sentence: [CLS] c_1 c_2 ... c_M [SEP]     (M ≤ 8,190, random subsample if longer)
        │ cCRE embedding (512-d) + rank embedding (512-d)   (+ optional condition embedding on [CLS])
        ▼
EpiAgent transformer: 18 bidirectional encoder blocks, 8 heads
        │
   ├─ contextual cCRE embeddings ──> RLM discriminator (warm-up only)
   ├─ [CLS] = cell embedding ⊕ input cCRE embedding ──> CCA binary classifier
   └─ [CLS] ──> signal decoder (one linear layer) ──> accessibility of all cCREs
```

### 3.2 Corpus and tokenisation

Peak calling across the unlabelled corpus would bias cCREs towards abundant cell types, so the authors instead merged published cCRE sets from three atlases (adult human tissues excluding brain, adult human brain, and blood/bone marrow), joined overlapping intervals, and dropped cCREs accessible in fewer than 100 cells. Cells with fewer than 100 accessible cCREs were removed. TF-IDF does not change which entries are zero, so tokenisation keeps exactly the accessible cCREs and orders them by transformed value. The maximum length of 8,192 balances cost against coverage. Each forward pass randomly subsamples cells that exceed it, and a supplementary analysis justifies the choice.

### 3.3 Pretraining

- **CCA:** for a cell with M accessible cCREs, sample min(α·M, P−M) inaccessible cCREs. Concatenate the cell embedding with the pre-transformer embedding of each accessible and each sampled cCRE, then classify accessible versus not with weighted BCE (pos_weight = α). α grows over training: 1, 2 and 5 for each third of the 12 epochs. Using the raw embedding table also trains the huge cCRE embedding module directly, which speeds convergence.
- **SR:** the cell embedding is decoded to a binary accessibility vector over all cCREs with BCE (pos_weight = 100). Classification instead of regression converges faster and lets the corpus store only cCRE indices. A supplementary analysis also favours classification over fitting TF-IDF values.
- **RLM:** training with only CCA and SR sometimes collapsed at the start, so during the first two epochs 50% of each sentence's tokens are replaced by inaccessible cCREs and a discriminator on each contextual embedding predicts which tokens are genuinely accessible (ELECTRA-style).

### 3.4 Downstream adaptation

- **Unsupervised feature extraction:** continue CCA + SR on the new dataset with α fixed at 1. Zero-shot embeddings are also usable.
- **Supervised annotation:** [CLS] embedding → three-layer MLP (256, 128 hidden units) trained with focal loss for rare types.
- **Imputation:** the signal decoder reconstructs the cell-by-cCRE matrix from the cell embedding.
- **Perturbation response:** add a learnable [PER] embedding (single stimulation) or a gene-perturbation embedding (genetic, from a GNN over a Gene Ontology graph so unseen genes get embeddings) to the [CLS] input of an unperturbed cell, and decode the post-perturbation profile.
- **Integration and mapping:** a batch-specific embedding on [CLS] gives batch-invariant embeddings for a reference; query cells are mapped via mutual nearest neighbours and labelled from their 20 nearest reference neighbours.
- **In silico cCRE knockout:** delete (or insert, then delete) a cCRE index in the cell sentence and track the cell embedding.
- **EpiAgent-B / EpiAgent-NT:** the signal decoder is replaced by an MLP classifier trained on a brain atlas (Li2023a) or a multi-tissue atlas (Zhang2021), then applied to new datasets without further training.

## 4. Results

Benchmarks use four held-out datasets: Kanemaru2023 (heart) and Li2023b (brain), which resemble the corpus, and Buenrostro2018 (haematopoiesis) and Ameen2022 (in vitro stem cells), which do not.

| Task | Setting | Main result |
|---|---|---|
| Unsupervised feature extraction | vs cisTopic, SCALE, PeakVI, SCALEX, scBasset, CASTLE; Leiden clustering, NMI / ARI | Fine-tuned EpiAgent best on all four datasets; zero-shot competitive on corpus-like data, especially brain; scBasset second on Buenrostro2018; embeddings recover haematopoietic trajectories and pseudo-time |
| Intra-dataset annotation | 2/3 reference, 1/3 query; vs PCA+SVM, MLP, EpiAnno, Cellcano, SANGO | Best on all datasets; on average 11.0% higher accuracy than Cellcano and 21.5% higher macro F1 than SANGO |
| Inter-dataset annotation | Brain references Li2023a / Lee2023 (both in the pretraining corpus) → query Li2023b | Consistently best; only EpiAgent and Cellcano handle inhibitory neurons well with Li2023a as reference |
| Imputation | vs scCASE, scOpen and raw data | Clustering on imputed data improves NMI by 11.1% and ARI by 18.6% over raw on average; highest correlation with cell-type mean profiles (median > 0.8) and with raw data at cCRE and cell levels |
| Stimulation response | LPS-stimulated bone marrow cells (dsciATAC-seq), one cell type held out at a time; vs scGen, scPRAM and mean-shift baselines | R² > 0.7 on mean accessibility change of the top 1,000 DA cCREs; > 90% accuracy on change direction for the top 100 up/down cCREs; lowest Wasserstein distance |
| Unseen genetic perturbations | CRISPR-sciATAC (GM12878, K562, MCF7) and Spear-ATAC (K562); 25% of perturbations held out; vs GEARS | Pearson correlation 24.2% higher than GEARS on Pierce2021; GEARS fails on Liscovitch-Brauer2021 and is near random on change direction |
| Integration and mapping | Brain reference from three datasets; vs zero-shot EpiAgent, PCA and the feature-extraction baselines | Best overall on NMI, ARI, kBET and iLISI; mapped 10x multiome query labels agree with marker gene expression, including rare endothelial cells |
| In silico cCRE knockout | Promoter knockouts vs Spear-ATAC CRISPR cells; ccRCC chimeric cells | Knocked-out cells move closer to CRISPR-edited cells for most genes (one-sided t-test P < 0.05); deleting EGLN3, ABCC1, VEGFA promoters shifts cells towards lower cancer-derived content, strongest for the ccRCC-specific EGLN3 and for the combination |
| Annotation of new datasets | EpiAgent-B on Li2023b, EpiAgent-NT on Kanemaru2023 | Accuracy > 0.88 and > 0.95; balanced accuracy and macro F1 > 0.8 |

Worth remembering: EpiAgent shows that the cell-sentence recipe transfers to chromatin once the pretraining objective is changed from token prediction to cell–cCRE alignment and reconstruction, and that one backbone can cover the whole scATAC pipeline, including perturbation prediction, which had no dedicated scATAC method. Caveats: the perturbation baselines were built for scRNA-seq (scGen, scPRAM, GEARS); the genetic perturbation test sets are small (5–19 perturbations per cell line); the inter-dataset annotation references were in the pretraining corpus; and the ccRCC knockout analysis uses synthetic chimeric cells, with the authors stressing that it does not imply causation.

## 5. Related work

- **[Geneformer](geneformer.md)**: the most direct template. EpiAgent's rank-ordered cell sentence of accessible cCREs is the chromatin analogue of Geneformer's rank value encoding, but EpiAgent replaces masked token prediction with CCA and signal reconstruction.
- **[scGPT](scgpt.md)**: the idea of adding condition and batch tokens for perturbation and integration follows the transcriptomic foundation models; scGPT is also a comparator in the ccRCC case study.
- **[GET](get.md)**: an accessibility model at pseudobulk, region level with motif features, aimed at expression and regulatory inference. The authors cite it as inspiration for future use of EpiAgent's contextual cCRE embeddings, whereas EpiAgent itself targets cell-level tasks.
- **[ChromFound](chromfound.md), [EpiFoundation](epifoundation.md), [Atacformer](atacformer.md)**: contemporaneous scATAC foundation models that tokenise peaks differently; EpiAgent's choice is a fixed universal cCRE vocabulary with one learned embedding per cCRE.

## 6. Limitations and open questions

- About 96% of the parameters sit in the cCRE embedding table and the signal decoder, both tied to the fixed human cCRE set. Regions outside it cannot be represented, and other species are excluded. The authors propose adding DNA sequence to share cCRE embeddings across species.
- Tokens carry only accessibility and rank; counts beyond binary are reduced to TF-IDF order, and cells with more than 8,190 accessible cCREs are randomly subsampled at each pass.
- The pretraining recipe needs care: the authors needed an RLM warm-up to avoid collapse and a staged α schedule for CCA. How sensitive the model is to these choices is in the supplement, not the main text.
- The "zero-shot" annotation models are supervised classifiers trained on one brain atlas and one multi-tissue atlas; they can only output the cell types those atlases contain.
- The contextual cCRE embeddings are not used for regulatory network analysis or gene expression prediction; the authors list both as future work, so the claim that attention captures regulatory networks is not directly tested.
- Several analyses (task ablations, the maximum length, VAE versus Transformer pretraining) appear only in supplementary notes and are summarised in a sentence each in the main text.
