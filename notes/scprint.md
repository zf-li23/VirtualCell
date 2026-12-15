---
node: scPRINT
status: done
filled: 2026-12-14
---

# scPRINT

> A bidirectional transformer pretrained on over 50 million cellxgene cells with denoising, bottleneck reconstruction and hierarchical label prediction, designed so that its attention heads can be read out as cell type-specific, genome-scale gene networks, while also giving zero-shot denoising, annotation and batch-corrected embeddings.

| At a glance | |
|---|---|
| Architecture | BERT-like bidirectional encoder (FlashAttention2, pre-norm), released at several scales from 2M to 100M parameters; ZINB expression decoder; class decoders on placeholder tokens |
| Input | Up to 2,200 genes per cell: frozen ESM2 protein embedding of the gene + genomic-location encoding + MLP of log2(x+1); padded with unexpressed genes; placeholder tokens for total count, default cell embedding, cell type, disease, sex, ethnicity, assay, organism |
| Objective | Sum of: denoising (reconstruct the original profile from a ~60% downsampled one, ZINB likelihood), bottleneck learning (reconstruct expression from the cell embeddings alone), hierarchical label classification, and a contrastive term to disentangle the class embeddings |
| Parameters | several sizes from 2M to 100M (exact per-size counts not given) |
| Training data | >50M cells (human and mouse primary cells, 800+ cellxgene datasets), ~80B tokens; the medium model trains on one A40 in 48 hours |

## 1. Problem and motivation

Gene network (GN) inference from scRNA-seq remains hard: it is under-constrained, most methods do not scale to genome-wide networks, they need many cells (so cell state-specific networks are difficult), and benchmarks such as BEELINE show little progress. Foundation models trained on tens of millions of cells could help, and scGPT had proposed reading gene interactions from attention. scPRINT is built specifically for GN inference, with inductive biases and pretraining tasks chosen so that attention matrices carry meaningful gene–gene structure, and it adds a broad atlas-level benchmark using real (not only simulated) ground truths.

## 2. Core idea

1. **Pretraining tasks that reward a good gene network.** A good network should help denoise a cell (in the spirit of ADImpute), so the main task is upsampling a downsampled profile rather than masked prediction. A bottleneck task forces the whole profile to be rebuilt from cell embeddings only, and label prediction pushes the internal model to be cell type-specific.
2. **Gene networks straight from attention.** Attention matrices (row-normalised) are averaged over the cells of a state by averaging their queries and keys, giving a gene × gene network in one forward pass for 1 to 10,000 cells. Heads can be averaged all together, or a subset can be selected with a ridge classifier trained on part of a ground-truth network (inspired by ESM2's contact prediction from attention).
3. **Fewer priors on how expression is encoded.** Gene identity comes from frozen ESM2 protein embeddings (from UCE), location from a genomic positional encoding, and expression from an MLP on log counts instead of ranks (Geneformer) or bins (scGPT). Unexpressed genes are included so the model can tell true zeros from dropouts, and the decoder outputs ZINB parameters per gene, with dispersion predicted per cell rather than fixed per gene.

## 3. Method

### 3.1 Overview

```text
cell counts ──► downsample (~60% of transcripts dropped: Poisson thinning + gene dropout)
   │   2,200 genes (expressed, padded with unexpressed)
   ▼
token_j = ESM2(gene_j) [frozen] + PE(genomic location_j) + MLP(log2(x_j+1))
   + placeholders: [total count][default emb][cell type][disease][sex][ethnicity][assay][organism]
   ▼
bidirectional transformer
   ├── gene outputs ──► MLP ──► ZINB(μ, θ, π) per gene  (denoising loss vs original counts)
   ├── placeholder outputs ──► disentangled cell embeddings ──► hierarchical classifiers
   │                         └► re-encode embeddings alone ──► ZINB reconstruction (bottleneck)
   └── attention heads ──► (avg over cells via mean Q, K) ──► gene network
```

### 3.2 Denoising as upsampling

Downsampling uses a zero-inflated Poisson: about half of the dropped counts come from Poisson thinning per gene, the other half from setting whole genes to zero. The model receives the noisy profile and the total count, and predicts ZINB parameters for the original profile. Because total count is an input, the model can generate a profile at any requested sequencing depth. The ablation reported in the supplement compares this against masking, and the main text states denoising performed better.

### 3.3 Disentangled embeddings and hierarchical classification

Each placeholder token becomes a class-specific embedding (cell type, disease, assay, etc.), and a contrastive term pushes them apart. Labels follow ontologies: the model predicts only leaf labels (about 400 cell types), and when a training label is coarse, the loss uses the log-sum-exp over its descendant leaves, so coarse annotations still give a training signal without blurring fine-grained prediction. Weighted random sampling over label combinations (factor 50) counters class imbalance.

### 3.4 Gene network extraction

Networks are computed over the same cells and genes as baselines (e.g. 1,024 cells, top 5,000 genes) or genome-wide by averaging over different gene subsets per cell. Since softmax normalises rows, rows are treated as targets and columns as regulators; for literature networks like Omnipath, where many sources have few targets, the transpose is compared.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| GN vs Omnipath | 26 cell types from kidney, retina, colon test datasets; vs scGPT, Geneformer v2, DeepSEM, GENIE3 | scPRINT (Omnipath-selected heads) best on average AUPRC/EPR; all-head scPRINT still beats scGPT and Geneformer v2 on EPR; scGPT and scPRINT recover 42% and 67% more connections than GENIE3 |
| GN biological features | Same networks | scPRINT and scGPT hubs enriched for TFs, others not; 20% of TFs with ENCODE data have edges enriched for their ENCODE targets in scPRINT networks, scGPT shows no such enrichment |
| GN vs cell type-specific truths | McCalla et al. ChIP-seq ∩ Perturb-seq (human and mouse ESC); genome-wide Perturb-seq in K562 | On McCalla, scPRINT outperforms others but results are highly variable; head selection on half of the ground truth helps substantially. On genome-wide Perturb-seq GENIE3 is best with scPRINT second, and scPRINT with heads selected on that ground truth beats GENIE3 |
| Simulated GN | SERGIO data from RegNetwork | Only scPRINT recovered meaningful connections |
| Zero-shot denoising | Ciliary body, colon, retina; 70% of transcripts removed | Competitive with MAGIC and KNNsmoothing2 overall; better on rare cell states, since it works per cell |
| Zero-shot annotation | openproblems human pancreas | 62% accuracy over >200 possible labels, well above CellTypist; macro-F1 similar to logistic regression and XGBoost that train on the test dataset |
| Zero-shot batch correction | openproblems pancreas and lung | Clear batch removal but below scVI and scGEN; stronger than zero-shot scGPT and Geneformer v2; best among methods not using batch labels |
| Case study | BPH and normal prostate atlas (83k cells) | Disease-specific fibroblast networks with PAGE4 as a differential hub, linking metal/ion transport, oxidative stress and inflammation |

The most memorable lesson is that network quality depends heavily on which ground truth is used: Omnipath, McCalla and genome-wide Perturb-seq overlap little, and the heads that predict one do not predict the others. The authors therefore recommend averaging all heads unless high-confidence interactions for the relevant context are available. Smaller models did better with all-head averaging, while larger models benefited more from head selection, consistent with some heads in large models carrying mostly noise.

Cautions: head-selected variants use part of the evaluation ground truth; the authors could not confirm that the GN test datasets were absent from pretraining; and GENIE3 remains competitive or better on the largest real ground truth without head selection.

## 5. Related work

- **[scGPT](scgpt.md)**: the main foundation-model baseline; scPRINT replaces binned values with an MLP on log counts, masking with denoising, and attention-difference GRNs with direct, head-selectable attention networks.
- **[UCE](uce.md)**: source of the frozen ESM2 protein embeddings and genomic-location encoding for genes.
- **[scFoundation](scfoundation.md)**: its downsampling-and-masking pretraining is the closest precedent for scPRINT's denoising task.
- **[scPRINT-2](scprint-2.md)**: the successor from the same group.

## 6. Limitations and open questions

- Inferred networks are attention-based associations, not signed or causal regulation; inhibition is not assessed.
- Ground truths disagree strongly, so "best method" depends on the benchmark; head selection needs trusted interactions that are often unavailable.
- Zero-shot only: fine-tuning is not evaluated, and batch correction remains below dedicated tools.
- Annotation confuses closely related pancreatic endocrine types (A, B, D, E cells).
- The context of 2,200 genes covers all expressed genes for most but not all cells; genome-wide networks are approximated by averaging over gene subsets.
- Exact parameter counts and configurations per model size, and the ablation numbers, are in supplementary tables not included in the available text.
