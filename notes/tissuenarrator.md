---
node: TissueNarrator
status: done
filled: 2026-12-14
---

# TissueNarrator

> Write a patch of spatial transcriptomics tissue as one "spatial sentence": each cell's coordinates, optional metadata and Cell2Sentence-style ranked gene list, ordered by a proximity-based walk through the patch. Then fine-tune a general LLM (Qwen3-4B) with plain next-token prediction, so it can generate a missing cell from its neighbours, simulate neighbourhood and genetic perturbations, and answer questions about tissue regions.

| At a glance | |
|---|---|
| Architecture | Qwen3-4B-Base decoder fine-tuned with LoRA; no spatial encoder or positional embedding, since coordinates are written as numbers in the text |
| Input | Spatial sentence for an L × L µm neighbourhood: for each cell "(x, y), metadata (such as cell type or region), genes ranked by expression", serialised by a distance-weighted random walk from an anchor |
| Objective | Next-token cross-entropy over the whole spatial sentence (genes within a cell, then the next cell given the earlier ones); optional further fine-tuning on Q&A data |
| Parameters | 4B (Qwen3-4B-Base, LoRA fine-tuning) |
| Training data | 32k-token context, 3 epochs; data: MERFISH whole mouse brain (129 sections, 2.6M cells, 1,122 genes), Perturb-FISH melanoma (35 perturbations, 500 genes), CosMx ovarian cancer (48 samples, 979 genes) |

## 1. Problem and motivation

Cells behave according to their tissue surroundings, and spatial transcriptomics measures expression together with position. Existing spatial models such as Nicheformer and scGPT-spatial mostly produce embeddings for tasks like domain identification or deconvolution. They cannot generate how a cell's expression would look in a different spatial context, which is what in silico perturbation needs. They also do not use language, so they miss the biological knowledge already in pretrained LLMs. Text-based single-cell LLMs (Cell2Sentence, Cell-o1) do use that knowledge but treat cells one at a time, with no spatial context.

## 2. Core idea

Make a tissue readable as language. Each cell becomes a cell sentence with its coordinates written as plain numbers, which the authors found works better than learned positional embeddings because the LLM already has some sense of numbers and geometry. Cells in a neighbourhood are put in a sequence by a walk that keeps nearby cells close together, so each earlier cell gives useful context for the next. Next-token prediction then teaches two things at once: the order of genes within a cell, and which cell (type and expression) is likely given the cells before it. Generating a cell at a chosen position after editing the context gives counterfactual experiments with no new architecture.

## 3. Method

### 3.1 Spatial sentences

```text
cell i  = (x_i, y_i), metadata m_i (optional: cell type, region, ...), ranked genes o_i (G1, G2, G3, ...)
section ─ split into L×L µm squares ─► neighbourhood j
order: pick an anchor (centre or one of 4 corners, at random); repeatedly sample an unvisited cell
       with probability decreasing in distance (temperature τ = 1)
spatial sentence S_j = (s_σ1, s_σ2, ..., s_σn) ─► Qwen3-4B (LoRA), next-token prediction
```

The traversal builds on GeST but gives nearby cells more weight and adds controlled randomness so that the model does not overfit to one ordering.

### 3.2 Training

Qwen3-4B-Base is fine-tuned with LoRA through Unsloth for 3 epochs, using a 32k-token context to fit long neighbourhoods. The loss is the standard causal language-modelling cross-entropy over the spatial sentence.

### 3.3 Inference and tasks

- **Cell generation:** given the neighbours and a target position, generate the target's cell sentence. In conditional mode the user also gives the target's cell type or other metadata; in unconditional mode the model infers the identity as well. A per-dataset linear fit between expression and within-cell rank turns generated ranks back into expression values.
- **Neighbourhood perturbation:** change the composition of the context (for example, transplant a cell type into another region) and generate the affected cells.
- **Genetic perturbation:** put a knocked-out cell into the context and generate its neighbours.
- **Conversational querying:** further fine-tune on a small Q&A set about anatomical structures (abundant cell types, top genes, region descriptions).

## 4. Results

Most quantitative comparisons are shown only in figures, so the table lists the numbers stated in the text.

| Experiment | Metric | Result |
|---|---|---|
| Mouse brain: pericytes near vs far from border-associated macrophages (generated) | Spearman ρ of log fold changes with ground truth | 0.67 |
| Mouse brain: astrocytes near vs far from inhibitory immature neurons | Spearman ρ of log fold changes | 0.87 |
| Ovarian cancer: generated immune cells, subtype signatures | AUROC | above 0.67 for monocytes, B cells, CD8+ T cells; above 0.5 for all subtypes |

- **Cross-type cell generation** (same-type neighbours removed) on mouse brain: TissueNarrator has the highest NDCG@k and Overlap@k (k = 10, 30, 50) against nearest neighbour, class mean, Nicheformer with an MLP head, zero-shot C2S-Scale-2B and the untuned Qwen base, and stays strong in the unconditioned setting. Ablations (in the supplement) say that coordinates, metadata, neighbour context and the traversal strategy each matter.
- **Biology recovered:** in generated cells it finds ncWNT and EPHA signalling and the reported Sfrp1 upregulation in astrocytes near immature neurons (no baseline did). In ovarian cancer it recovers many tumour-infiltration-programme genes for CD8+ T cells and monocytes.
- **Neighbourhood perturbation:** moving thalamic glutamatergic neurons next to olfactory ensheathing cells predicts lower ECM pathway expression in those cells, which fits their known role in ECM remodelling. This is a hypothesis, not a validated result.
- **Genetic perturbation** (Perturb-FISH, leave one perturbation out): log fold changes of generated T cells next to an unseen knockout cell agree with the measured ones, including the relative size of the effect (smaller for CHUK, larger for MAP2K2).
- **Q&A:** on held-out structure names, TissueNarrator outperforms fine-tuning the Qwen base directly. Only examples are shown in the main text.

## 5. Related work

- [Cell2Sentence](cell2sentence.md) supplies the ranked gene sentence that TissueNarrator extends with coordinates and neighbours. Its scaled successor [C2S-Scale](c2s-scale.md) is a zero-shot baseline, and that line of work already did multi-cell prompts but without explicit spatial layout.
- [Nicheformer](nicheformer.md) is the main spatial foundation model baseline: a non-language transformer that learns embeddings from dissociated and spatial cells, used here with an MLP head to predict expression.
- [CELLama](cellama.md) also adds neighbourhood information to cell text, but only as a few phrases for a sentence encoder used for embedding and annotation, not for generation.

## 6. Limitations and open questions

- Expression is reduced to gene rank. Quantities come back only through a per-dataset linear fit of rank to expression, so absolute changes are approximate.
- The 32k context limits neighbourhoods to a few hundred cells, which rules out long-range or tissue-scale effects.
- Main quantitative results (NDCG, overlap) are only in figures, and evaluation is on three datasets, each used for different tasks; the genetic perturbation test covers one cell line and 35 knockouts.
- The neighbourhood transplant and immune-programme findings are agreements with prior reports or plausible hypotheses, not experimentally tested predictions.
- Panels of 500 to 1,122 genes mean the ranked lists cover targeted panels only. How the approach handles whole-transcriptome spatial data, or transfers across technologies without retraining, is not shown.
- Only a 4B model is tested; the authors expect larger models and chain-of-thought to help but do not show it.
