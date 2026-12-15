---
node: CellTok
status: done
filled: 2026-12-14
---

# CellTok

> Compress each cell into 32 discrete codes with a VQ-VAE, add the 256 codebook entries to Qwen2.5-7B's vocabulary, and train the LLM autoregressively on mixed cell-token and text sequences (early fusion), so that one model can describe and generate cells and, because cells are now short, reason over whole populations of up to 100 cells, including cell-cell communication.

| At a glance | |
|---|---|
| Architecture | VQ-VAE cell tokenizer (MLP encoder/decoder with LayerNorm and PReLU, 256-entry codebook, 32 segments of dimension 8) + Qwen2.5-7B-Instruct with extended vocabulary, fine-tuned with LoRA (about 2% of parameters) |
| Input | Log-normalised expression on a fixed 5,000-gene panel, tokenised to `<cell_token_start>` + 32 codes + `<cell_token_end>`, interleaved with text |
| Objective | Tokenizer: MSE reconstruction + codebook and commitment losses. LLM: next-token prediction on cell-to-text (comprehension) and text-to-cell (generation) pairs, then task fine-tuning |
| Parameters | Qwen2.5-7B-Instruct with LoRA (about 2% of parameters) + VQ-VAE tokenizer (size not reported) |
| Training data | 68M CELLxGENE cells (285 tissues, 660 cell types), split by study into 63.8M train / 4.7M test; 5M code-text pairs mixed 1:1 with general text for the LLM; 340 h on 2 A100s |

## 1. Problem and motivation

Large cellular models embed each cell as a long continuous vector that is hard to combine with the knowledge and reasoning in LLMs, and because each cell is handled individually they are poorly suited to modelling interactions in cell populations. LLM-based approaches have their own problems: CellWhisperer's CLIP matching cannot generate, Cell2Sentence's ranked gene names lose quantitative information, marker-gene prompting (GPTCelltype) is limited, and in all cases one cell takes many tokens, so large populations do not fit in context.

## 2. Core idea

Treat cells like images in early-fusion multimodal LLMs (Chameleon-style): learn a discrete tokenizer, then make the tokens part of the LLM's vocabulary so the model reads and writes them exactly like words. A product-quantisation style VQ-VAE splits the latent into 32 segments, each replaced by its nearest code from a shared 256-entry codebook, giving a 32-token "word" per cell that still reconstructs the expression profile well. Short cell representations are the key enabler for population-level tasks: 100 cells take about 3,400 tokens, so the LLM can attend across a whole group and answer questions about its composition, disease state or signalling.

## 3. Method

### 3.1 Overview

```text
cell expression (5,000 genes, log-normalised) ─► encoder ─► z (256-d) ─ split into 32 × 8 ─► nearest of 256 codes ─► 32 code ids
                                                         └─ decoder reconstructs x' (MSE) ─┘
Qwen2.5-7B vocabulary + <code_0..255>, <cell_token_start/end>
CellTok-base: "<cell> c1..c32 </cell>" ─► "This cell is a mature NK T cell from the blood of ..."   (comprehension)
              "Generate a cell. This cell is an alveolar macrophage ..." ─► "<cell> c1..c32 </cell>" ─► decoder ─► expression  (generation)
task fine-tuning: annotation, generation, group annotation, disease state, cell-cell communication, Q&A
```

### 3.2 Cell tokenizer

All datasets are aligned to a shared 5,000-gene panel and log-normalised. The encoder output is split into 32 segments of dimension 8; each is quantised to its Euclidean-nearest codebook vector, the quantised segments are concatenated and decoded. Losses follow VQ-VAE (reconstruction MSE, codebook loss, commitment loss weighted by β). Ablations show that, at fixed total latent size, fewer segments hurts both latent and reconstruction quality, while codebook size and code dimension have no consistent effect; the chosen setting is 256 / 32 / 8. Against scVI, PCA and NMF the discrete latent gives comparable latent-space and reconstruction metrics (details in the appendix), and code usage differs systematically across cell types.

### 3.3 LLM training and task variants

GPT-4o converts each cell's metadata into a descriptive sentence, giving code-text pairs. CellTok-base is trained with LoRA on attention, feed-forward, token embedding and output projection layers, using 5M pairs mixed 1:1 with a general corpus to preserve language ability (batch 64, 3 epochs). Task-specific variants are then fine-tuned: CellTok-annotation and CellTok-generation per dataset, and population models (CellTok-homogeneous, -heterogeneous, -disease, -CCC, and CellTok-mix trained on several population tasks). For cell-cell communication, CellChat pathway lists for each source-target cell type pair serve as the targets.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot cell type annotation | Held-out small intestine, brain, blood studies; labels aligned with uHAF | Small intestine accuracy 0.64 for CellTok-base, equal to Cell2Sentence and above CellWhisperer (0.56) and GPT-4o (0.46); beats much larger LLMs prompted GPTCelltype-style |
| Fine-tuned annotation | 10,000 train / 1,000 test cells per dataset | CellTok-annotation competitive with scGPT, Geneformer, TOSICA |
| Expression generation | Same three studies; SCC, PCC, ED, NMI, AMI | Much better than Cell2Sentence, on par with scDiffusion |
| Homogeneous group annotation | Lung COVID-19 atlas, train donor ctr53, test ctr55; groups of 10-20 / 20-50 / 50-100 cells | CellTok-mix 0.90 / 0.93 / 0.98 accuracy vs best per-cell voting baseline 0.90 / 0.90 / 0.93 (CellTok-annotation) and 0.87 / 0.90 / 0.91 (Cell2Sentence); the single-task CellTok-homogeneous reaches only about 0.80 |
| Heterogeneous group annotation | Groups mixing two of seven cell types, including confusable T cell subsets | CellTok-heterogeneous 0.85 / 0.86 / 0.81 vs best baseline Geneformer 0.66 / 0.68 / 0.65; zero-shot CellWhisperer 0.03 to 0.10 |
| Disease state within groups | Healthy vs COVID-19 cells mixed in groups | Cell type accuracy 0.95 to 0.98; disease recall about 0.68-0.70 and precision about 0.65-0.67 (no baseline) |
| Cell-cell communication | CellChat pathways, 10 training and 4 test donors | Fine-tuned CellTok-CCC far above random and zero-shot variants, also without cell type labels; predicted pathways closest to the test donor's ground truth rather than any training donor |
| Backbone ablation | Qwen2.5 0.5B / 3B / 7B, LLaMA3-8B, zero-shot annotation | Larger backbones generally better and the tokenizer works across model families |

The idea worth remembering is that a compact discrete cell vocabulary turns population-level reasoning into ordinary long-context language modelling, which per-cell embedding or gene-sentence approaches cannot do at this scale. Caveats: population experiments use a single lung dataset with one or two donors per split, the CCC "ground truth" is CellChat output rather than measured communication, single-task CellTok-homogeneous underperforms simple per-cell voting, zero-shot annotation accuracy is moderate (0.64 on one dataset), and the backbone ablation numbers are not cleanly monotonic in the extracted table.

## 5. Related work

- **[Cell2Sentence](cell2sentence.md)**: the gene-name serialisation route; CellTok argues it loses quantitative information and costs too many tokens per cell for population tasks, and outperforms it on generation.
- **[CellWhisperer](cellwhisperer.md)**: CLIP-style matching plus soft-token chat; CellTok contrasts this "matching" paradigm with a generative one in which cells are first-class vocabulary.
- **[RVQ-Alpha](rvq-alpha.md)**: also tokenizes cells into discrete codes for an LLM; it uses residual vector quantisation instead of CellTok's segment-wise codebook.
- **[CellHermes](cellhermes.md)**: a contrasting choice of interface; it gives the LLM a text-defined view of cells instead of learned cell tokens.
- **[Chameleon](https://arxiv.org/abs/2405.09818) / [VQ-VAE](https://arxiv.org/abs/1711.00937)** (Chameleon-style early-fusion models and VQ-VAE): the vision-language recipe that CellTok transfers to single-cell data.

## 6. Limitations and open questions

- The tokenizer uses a fixed 5,000-gene panel (authors' limitation); genes outside it are invisible to the model.
- 32 codes from 256 entries is a strong compression; how much fine-grained or rare-state information survives is only assessed by aggregate reconstruction metrics.
- The LLM sees codes with no intrinsic meaning, so all association between codes and biology must be learned from 5M pairs; how much of the LLM's prior knowledge is really used for cell understanding (rather than for answering follow-up text questions) is unclear.
- Population tasks are evaluated on one dataset with very few donors, and several tasks have no external baseline.
- Exact numbers for generation and the backbone ablation are hard to read from the extracted tables; I report only the paper's qualitative conclusions for these.
