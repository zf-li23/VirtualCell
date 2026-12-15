---
node: Geneformer
status: done
filled: 2026-12-14
---

# Geneformer

> A 6-layer Transformer encoder pretrained with masked gene prediction on about 30 million human single-cell transcriptomes, each encoded as a list of genes ranked by expression relative to that gene's corpus-wide non-zero median, so that it can be fine-tuned with little data for network-biology tasks and probed by deleting or activating genes in silico.

| At a glance | |
|---|---|
| Architecture | BERT-style Transformer encoder: 6 layers, 256-dim embeddings, 4 heads per layer, feed-forward size 512, full dense attention over 2,048 tokens |
| Input | Rank value encoding: genes ranked by depth-normalised expression divided by their non-zero median across the corpus, up to 2,048 genes per cell; vocabulary of 25,424 protein-coding and miRNA genes |
| Objective | Masked gene identity prediction (15% of genes masked) |
| Parameters | not reported |
| Training data | Genecorpus-30M: 29.9M human cells from 561 droplet-based datasets, 27.4M after QC; pretrained 3 epochs on 12 V100 GPUs in about 3 days |

## 1. Problem and motivation

Mapping gene regulatory networks lets one target core regulators rather than peripheral effectors, but it needs large amounts of transcriptomic data, often perturbation data, from the very context of interest. That is exactly what is missing for rare diseases and clinically inaccessible tissues. At the same time, public single-cell data from human tissues in general were growing fast, and existing cell-level models (e.g. XGBoost or deep networks for annotation) were trained from scratch per task and per tissue. The authors set out to bring NLP-style transfer learning to network biology: pretrain once on a broad unlabelled corpus to gain a general understanding of network dynamics, then fine-tune to many different tasks with limited task-specific data. The emphasis is on gene- and network-level predictions rather than cell annotation.

## 2. Core idea

- **Rank value encoding.** A cell is represented by the order of its detected genes, not their values. Each gene's depth-normalised count is divided by that gene's non-zero median over the whole corpus, then genes are sorted. Housekeeping genes, high everywhere, are pushed down; genes such as transcription factors, low in absolute terms but discriminative of cell state, move up (TFs indeed get significantly lower normalisation factors than other genes). The encoding is non-parametric and, the authors argue, more robust to technical biases in absolute counts. The non-zero median is used so that the factor is not weighted by how tissues are represented in the corpus; it is computed once and reused for all future data.
- **Masked learning on gene identities.** With 15% of positions masked, the model predicts which gene belongs at each masked position from the remaining genes of that cell. To solve this it must learn which genes co-occur at which relative levels in which cell states, i.e. a context-specific notion of gene networks, without any labels.
- **Perturbation by editing the encoding.** Since a cell is a ranked list, removing a gene simulates its loss and moving it to the front simulates activation. The cosine shift of the cell embedding, or of other genes' embeddings, is a readout of that gene's role in that context, available zero-shot or after fine-tuning.

## 3. Method

### 3.1 Overview

```text
raw counts per cell (droplet-based data only)
   │ normalise by total counts in the cell
   │ divide each gene by its non-zero median over Genecorpus-30M
   │ sort descending, keep up to 2,048 genes (covers 93% of cells fully)
   ▼
[g_1, g_2, ..., g_n]   gene tokens, position = rank
   │ 15% masked
   ▼
6 × Transformer encoder (256-d, 4 heads)  ──► predict masked gene identities
   │
   ├─ gene embeddings (second-to-last layer, 256-d, context-specific)
   ├─ cell embedding = mean of gene embeddings
   └─ attention weights per head and layer
fine-tuning: pretrained weights + one task-specific transformer layer → gene or cell classes
in silico perturbation: delete / move-to-front a gene → cosine shift of embeddings
```

### 3.2 Corpus and tokenisation

Genecorpus-30M was assembled from public sources (GEO, SRA, HCA, Single Cell Portal, PanglaoDB and many others) into uniform files. Malignant cells and immortalised cell lines were excluded because their high mutational burden can rewire networks, and only droplet-based platforms were kept so expression units are comparable. Cells were kept if total counts and mitochondrial fraction were within 3 s.d. of the dataset mean and if they had at least seven detected genes (so 15% masking reliably hits a gene). The vocabulary is 25,424 genes plus padding and mask tokens; only detected genes are stored, as ranked tokens.

### 3.3 Architecture and pretraining

Depth was set to the maximum the corpus could support, and the input size to cover the genes typically detected per cell; both were chosen for full dense attention rather than an efficient approximation. Pretraining used Adam with weight decay, max learning rate 1e-3 with linear warmup over 10,000 steps, batch size 12, three epochs. Because 2,048 tokens is large for dense attention, the authors used length-grouped dynamic padding (a 29.4× speedup) and DeepSpeed partitioning and offloading. Small ablations on 100,000-cell subsamples showed equivalent loss across random seeds, slightly lower loss for 15% masking than 5% or 30%, and no difference in a downstream task whether or not the fine-tuning cells were in the pretraining corpus.

### 3.4 Fine-tuning

Fine-tuning initialises from the pretrained weights and adds one task-specific transformer layer, with either gene-level or cell-level labels. To show the value of pretraining, all applications deliberately used the same hyperparameters (max learning rate 5e-5, one epoch, batch size 12), varying only how many layers are frozen: tasks closer to the pretraining objective benefit from freezing more layers. Gene classification is evaluated by fivefold cross-validation over gene labels.

### 3.5 In silico perturbation

- **Deletion:** remove the gene from the rank encoding and measure cosine similarity between original and perturbed cell embeddings (predicted deleterious effect) or the embeddings of the remaining genes (which genes respond). Several genes can be deleted together.
- **Activation:** move the gene(s) to the front of the encoding; reprogramming is modelled the same way by adding OSKM to the front.
- **Disease modelling and in silico treatment:** fine-tune to separate healthy and disease states, then search for deletions or activations that shift healthy cells towards disease, or diseased cells back towards healthy, compared against a distribution from random genes.

## 4. Results

Gene-level baselines are SVM, random forest and logistic regression on gene ranks or counts, plus non-pretrained Transformers of the same or shallower depth. AUCs are fivefold cross-validation means ± standard error.

| Task | Setting | Main result |
|---|---|---|
| Dosage-sensitive vs insensitive TFs | Fine-tuned on 10,000 cells | AUC 0.91 vs best baseline 0.75 (SVM on ranks); non-pretrained Transformers 0.41–0.56 |
| Effect of pretraining corpus | Same task, corpora of increasing size, diverse vs single-tissue | Larger and more diverse corpora consistently improve the downstream AUC |
| New dosage-sensitive disease genes | No further training; Collins et al. CNV genes | 96% concordance for high-confidence and 84% for moderate-confidence genes in fetal cerebral cells; moderate genes predicted at lower rates in adult neurons and random cells |
| In silico deletion, zero-shot | Fetal cardiomyocytes | Cardiomyopathy and structural heart disease genes more deleterious than hyperlipidaemia controls; TEAD4 nominated, and its CRISPR knockout reduced contractile stress of iPSC cardiac microtissues |
| Bivalent chromatin | ~15,000 ESCs, labels from 56 conserved loci | AUC 0.93 (vs unmethylated) and 0.88 (vs H3K4me3-only); trained on 56 loci, genome-wide AUC 0.78 |
| TF regulatory range | ~34,000 cells of iPSC→cardiomyocyte differentiation | AUC 0.74; baselines near random (0.48–0.59) |
| NOTCH1 network | ~30,000 Heart Atlas endothelial cells | Central vs peripheral AUC 0.81, above all baselines; N1 targets vs non-targets also improved; nearly unchanged down to 5,000 cells; 884 more relevant aortic ECs give 0.74, above baselines trained on 30,000 |
| Attention analysis | Pretrained model, no fine-tuning | 20% of heads attend TFs more than other genes; some heads favour central network nodes; final layers dominated by heads on top-ranked genes |
| Network connections | In silico deletion of GATA4 / TBX5 in cardiomyocytes | Direct ChIP-seq targets more affected than indirect targets or housekeeping genes; joint deletion affects cobound targets more than the sum of single deletions |
| Batch robustness / transfer | Aortic aneurysm data; Drop-seq → DroNc-seq | Cell embeddings cluster by cell type rather than patient; fine-tuned on Drop-seq, 84% accuracy on DroNc-seq, with better platform mixing than ComBat or Harmony |
| Cell type annotation | Several human tissues vs CaSTLe (XGBoost) and scDeepSort | Higher accuracy and macro F1, with a larger gap as the number of classes grows |
| Cardiomyopathy modelling | Cardiomyocytes from 9 non-failing, 11 HCM, 9 DCM hearts | 90% out-of-sample accuracy; 447 (HCM) and 478 (DCM) genes whose loss shifts healthy cells towards disease; in silico treatment nominated targets (e.g. ADCY5, SRPK3 for HCM); CRISPR knockout of GSN and PLN significantly improved contractile stress of TTN+/− microtissues |

The finding most worth remembering is the pairing of rank value encoding with in silico perturbation: it turned a pretrained single-cell model into a hypothesis generator whose candidates (TEAD4, GSN, PLN) were tested in engineered cardiac tissue. Points to read with caution: the gene-level tasks have small label sets and the baselines are simple classifiers on expression; fine-tuning hyperparameters were deliberately untuned; and the experimental validations cover a handful of genes in one disease model (of four DCM candidates tested, significant improvement is reported for two).

## 5. Related work

- **[BERT](https://doi.org/10.18653/v1/N19-1423)**: Geneformer adapts masked language modelling, with genes as tokens and rank as position.
- **[scBERT](scbert.md)**: contemporaneous model that keeps binned values for all genes with Performer attention, aimed at annotation; Geneformer discards values, relies on rank and corpus-level normalisation, and targets network biology.
- **[tGPT](tgpt.md)**: also tokenises cells as ranked gene lists, but ranks raw expression and predicts the next gene autoregressively.
- **[GeneCompass](genecompass.md)**: builds on rank-style encoding and adds expression values, prior-knowledge embeddings and mouse data.
- **[Geneformer-V2](geneformer-v2.md)**: the same group's follow-up, with a larger corpus, longer input and larger models.

## 6. Limitations and open questions

- The authors acknowledge that ranks do not fully use the quantitative information in counts. As a result the model cannot predict expression changes directly, and perturbation is limited to removing a gene or moving it to an extreme rank (subtler shifts are suggested but not tested).
- The 2,048-token input truncates the low-rank tail for the 7% of cells with more detected genes.
- Embedding-shift scores are relative; significance is judged against random-gene perturbations, and what absolute shift is biologically meaningful is not established.
- The corpus is human only and excludes malignant cells and cell lines, so cancer and other species are outside its training distribution.
- Most evaluations involve fine-tuning; the zero-shot quality of the embeddings is shown only qualitatively (batch robustness, clustering). Later independent zero-shot evaluations of single-cell foundation models, Geneformer among them, have been less favourable, so the gains may depend on fine-tuning.
- Many tasks, including the in silico perturbation results, come from the cardiovascular domain the authors know best; how well the approach generalises to other systems is less tested.
