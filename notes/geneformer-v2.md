---
node: Geneformer-V2
status: done
filled: 2026-12-14
---

# Geneformer-V2

> Geneformer-V2 scales the original rank-value-encoding Geneformer to a deduplicated ~104M-cell corpus, a 4,096-gene input and up to 316M parameters, shows power-law scaling of masked gene prediction, and uses 4-bit QLoRA (and 8-bit inference) so the larger models stay cheap to fine-tune and run.

## At a glance

| | |
|---|---|
| Architecture | Dense BERT-style transformer encoder; models of 38M, 65M, 104M, 228M and 316M parameters (8 to 18 layers); GF-316M has 18 layers, 1,152 dimensions, 18 heads |
| Input | Rank value encoding of up to 4,096 protein-coding genes per cell, vocabulary of 20,271 genes plus 4 special tokens |
| Objective | Masked gene prediction (15% of genes per cell), same as [Geneformer](geneformer.md) |
| Parameters | 38M, 65M, 104M, 228M, 316M |
| Training data | Genecorpus-104M: ~104M human cells, ~150 billion gene tokens |

## 1. Problem and motivation

The original [Geneformer](geneformer.md) was a ~10M-parameter model trained in 2021 on Genecorpus-30M with a 2,048-gene input. Since then public single-cell data has grown a lot, and other fields have shown that larger models trained on more data learn better. The authors ask whether transcriptional masked learning follows similar scaling laws, and whether a bigger Geneformer improves zero-shot and few-shot predictions on biologically hard tasks.

Larger models bring a practical cost: fine-tuning and large in silico perturbation screens need more GPU time and memory, which limits who can use them. The second goal is therefore to keep the large models accessible through quantization without losing accuracy.

The paper also responds to earlier critiques that single-cell foundation models do not predict masked genes better than a trivial baseline.

## 2. Core idea

Keep the Geneformer recipe unchanged (rank value encoding, dense encoder, masked gene prediction) and scale three things: corpus size and diversity, input length, and parameter count. Then show that loss follows a power law in parameters, and that the larger models are stronger zero-shot and few-shot learners. To make them usable, fine-tune through a frozen 4-bit quantized model with low-rank adapters (QLoRA), and run inference with an 8-bit model.

## 3. Method

### Pretraining corpus

Genecorpus-104M contains ~104 million human single-cell transcriptomes from 2,903 public datasets collected from many repositories (GEO, SRA, CELLxGENE, Human Cell Atlas and others). Studies were cross-checked by DOI to remove duplicated datasets, which the authors note would otherwise inflate cell counts substantially. Raw data were reprocessed uniformly to remove empty droplets, and cells needed at least seven detected protein-coding genes so that 15% masking reliably masks at least one gene. Malignant cells and immortalized cell lines were excluded. The corpus is balanced so that no single tissue dominates. A comparison of ~40M-parameter models with 2,048 input trained on the same number of tokens from Genecorpus-30M versus the more diverse Genecorpus-104M showed lower pretraining loss with the new corpus.

### Tokenization

Each gene's count is normalized by the cell's total count and divided by that gene's non-zero median expression across the corpus (computed on droplet-based, non-malignant cells). Genes are then sorted by this scaled value within the cell. This pushes ubiquitous housekeeping genes down and lifts genes such as transcription factors that are informative about cell state. Only detected genes are stored, so no compute is spent on zeros; absence from the ranking carries the information. A CLS token is added at the start and an EOS token at the end. The input size was doubled from 2,048 to 4,096, which fully covers 93% of cells in the corpus, at a quadratic increase in attention cost.

### Architecture

Dense transformer encoder units (self-attention plus feed-forward). Width-to-depth ratio is fixed at 64 (chosen by comparing models with equal parameters and different shapes), embedding dimension per head is 64, and the feed-forward size is 4 times the embedding dimension. ReLU activations, dropout 0.02. Implemented with Hugging Face Transformers.

### Pretraining

15% of the genes in each cell are masked and the model predicts which of the 20,271 genes belongs at each masked position. Optimization: Adam with weight decay fix, max learning rate 2e-4, cosine schedule with warm-up, effective batch size 432 (216 for the 228M model). For the scaling study every model was trained for 0.1 epoch; the final GF-104M was trained for 3 epochs and GF-316M for 1 epoch. Training used DeepSpeed (sharding parameters, gradients and optimizer states, with CPU offload) in FP32 on 8 to 24 H100 GPUs.

### Quantization and efficient fine-tuning

For fine-tuning, the FP32 model is quantized to 4-bit NormalFloat (NF4) with double quantization, kept frozen, and gradients flow through it into low-rank adapters (QLoRA). Adapter rank was 128 for gene-level tasks and 32 for cell-level tasks. For inference, weights are directly converted to 8-bit without adapters.

### Downstream use

- Gene embeddings: contextual hidden states of each gene, taken from the second-to-last layer (the last layer is more tied to the pretraining objective).
- Cell embeddings: the CLS token hidden state.
- Zero-shot evaluation: a linear layer trained on frozen embeddings. Few-shot: full fine-tuning with 100 cells. Fine-tuning: 10,000 cells.
- In silico deletion: remove a gene from the ranking and measure the cosine shift of the remaining gene embeddings, as in the original Geneformer.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Scaling | 38M to 316M parameters, held-out cells | Evaluation loss improves as a power law with parameters; larger models learn faster per token |
| Masked gene prediction | 104M model after 0.1 epoch on 10% of data vs most-frequent-gene-per-rank baseline | Geneformer clearly beats the baseline; accuracy rises with the number of detected genes per cell |
| Gene embedding robustness | Same gene across genome reference, Cell Ranger version, preservation method, scRNA vs snRNA | Same-gene embeddings stay highly similar; geometric separability index 1.0 |
| Gene-level tasks (dosage sensitivity, NOTCH1 targets, bivalent promoters, TF regulatory range) | Zero-shot, few-shot, fine-tuned vs SVM, RF, LR | GF-10M wins with fine-tuning but few-shot fails on the two hardest tasks; GF-104M few-shot beats fully fine-tuned baselines on all tasks; GF-316M zero-shot beats them on all tasks (bivalent promoter AUC 0.79 genome-wide) |
| Cell-level tasks | 159 tissue-by-cell-type classes and 78 disease classes from CELLxGENE | GF-316M zero-shot embeddings are the most separable; fine-tuning improves further and beats classifiers on raw counts or HVGs |
| Quantization accuracy | 4-bit QLoRA vs full precision | No significant change on gene-level or cell-level tasks; embeddings nearly identical; in silico GATA4 deletion shifts highly correlated |
| Quantization cost | GF-316M, same batch size | Fine-tuning: 15% of the time and 34% of the memory; inference: 33% of the time and 53% of the memory |

In a worked cost example, a genome-wide in silico deletion screen estimated at 32.8 days and about US$24,000 with the full-precision model drops to 5.9 days and about US$4,400 when quantized.

Cell embeddings were less robust than gene embeddings to the single-cell vs single-nucleus difference, because nuclei have far fewer detected genes. Fine-tuning on single-cell data alone was enough to map unseen single-nucleus data by cell type.

## 5. Related work

- [Geneformer](geneformer.md): the direct predecessor. V2 keeps its tokenization, objective and in silico perturbation method and changes only data, input length and size.
- [scFoundation](scfoundation.md), [AIDO.Cell](aido-cell.md) and [CellFM](cellfm.md): other attempts to scale scRNA encoders to hundreds of millions of parameters or more, but they model expression values with full gene sets instead of rank tokens; V2 shows that the rank-based design also scales.
- [scGPT](scgpt.md): a contemporary model with value-binned inputs; Geneformer-V2 does not benchmark against it.

## 6. Limitations and open questions

- Baselines are classical classifiers (SVM, random forest, logistic regression) and earlier Geneformer models; there is no comparison with other single-cell foundation models.
- The scaling study trains each model for only 0.1 epoch; whether the power law holds at full training is not shown.
- Dense attention over 4,096 tokens is quadratic in cost; the paper relies on DeepSpeed rather than an efficient attention variant.
- Cell embeddings are sensitive to the number of detected genes (single-nucleus data) in the zero-shot setting.
- Malignant cells are excluded, so cancer is underrepresented; the authors list continual learning toward such domains as future work.
- The text calls the original model GF-10M in most places but uses "GF-30M" once in the fine-tuning settings; it is unclear whether these are the same model.
- Exact per-task scores are mostly in figures and are not reproduced here.
