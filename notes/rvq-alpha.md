---
node: RVQ-Alpha
status: done
filled: 2026-12-14
---

# RVQ-Alpha

> Compress each cell into 8 residual vector quantisation codes (8 codebooks × 32 entries) that are added straight into Qwen3-4B's vocabulary, then teach the LLM what those codes mean with "evidence first" chain-of-thought data (name the genes, then conclude) and refine it with reinforcement learning whose reward checks answers against the Cell Ontology and checks gene claims against knowledge bases.

| At a glance | |
|---|---|
| Architecture | RVQ autoencoder (frozen after training) whose 256 codes become new tokens of Qwen3-4B-Thinking-2507; no projector or adapter; 10 tokens per cell (8 codes + 2 delimiters) |
| Input | Single-cell expression profiles encoded as RVQ codes, alone or as populations of 3 to 48 cells, plus a text instruction |
| Objective | Tokenizer: standard RVQ reconstruction objectives; LLM: continued pretraining and SFT with next-token prediction, then RL with verifiable rewards (GSPO) using an ontology-aware LLM judge, a gated reasoning score and a saliency-weighted fact-verification reward |
| Parameters | 4B (Qwen3-4B-Thinking LLM) plus the RVQ tokenizer |
| Training data | Data from a 31.5M-cell donor-level ScBank subset; about 225K continued-pretraining records, about 121K SFT conversations (from a roughly 600K-sample synthesised corpus), RL for 2,000 steps per task; 16 H20 GPUs |

## 1. Problem and motivation

To build a single autoregressive model that both interprets cells (annotation, disease) and generates them (perturbation responses), expression must enter the LLM's vocabulary. Each existing route has a cost. Continuous embeddings from scGPT-style models cannot be decoded through the vocabulary, so the LLM cannot generate cells. Ranked gene lists as text (Cell2Sentence) throw away quantities and spend many tokens per cell. A single-codebook VQ-VAE (CellTok) cannot spread its capacity across biological scales and still needs 34 tokens per cell. Newly added cell tokens also start with no meaning (a cold-start problem), and text-based reasoning models cannot check their biological claims against the actual expression of the cell.

## 2. Core idea

Residual quantisation gives a short, ordered code: the first codebook captures the largest variation and each later codebook encodes what is left, so the 8 codes may run roughly from lineage to finer state. Because the codes are ordinary vocabulary items, the LLM can read and write them without any adapter. The cold-start problem is solved through the training data rather than an alignment module: every training answer must first list the genes that support the conclusion. Predicting gene names from code positions pulls the code embeddings toward the LLM's existing gene-name representations. RL then rewards correct answers on an ontology scale and penalises hallucinated claims, but only once the model is accurate enough for the fact penalty to help.

## 3. Method

### 3.1 RVQ tokenizer and vocabulary

An encoder maps expression to a latent vector, which is quantised by 8 successive codebooks of 32 entries, each quantising the residual left by the previous ones. A symmetric decoder reconstructs expression. The (8, 32) setting beat five other (codebooks, size) settings on reconstruction and clustering. The 256 codes get token ids just after the text vocabulary, together with 5 structural delimiters, and the top 500 gene names are also added as tokens. The new embeddings are initialised so that they are spread apart. The encoder stays frozen for all LLM training.

```text
expression x ─► encoder ─► z ─► CB0 ─► residual ─► CB1 ─► ... ─► CB7   (8 codes, 32 entries each)
cell = <cell> c0 c1 ... c7 </cell>  (10 tokens)  ─► embedded in the same table as text tokens
instruction + cells ─► Qwen3-4B-Thinking ─► gene evidence ─► reasoning ─► label  (or RVQ codes for generation)
```

### 3.2 scCoT-Synth: evidence-first training data

A teacher LLM gets the RVQ codes, the task and scaffolding features (top expressed genes, known markers, active transcription factors, gene modules), and writes reasoning that starts with gene evidence ("elevated CD8A, CD8B, GZMB; absent CD4") before any conclusion. It also sees the true label but is told to reason as if discovering it, and validators flag answers that just restate the label. The student sees only the codes and the instruction, so it must learn to predict the gene evidence from the codes. The data cover cell-level tasks (cell type, tissue, disease, gene-name reconstruction, expression generation), population-level tasks on groups of up to about 50 cells, and continued-pretraining text written for different audiences and in different styles. A seven-layer check (structure, rubric-based LLM judging, RVQ arithmetic) filters the output, leaving about 600K samples over 46 task variants.

### 3.3 Three training stages

1. **Continued pretraining:** next-token prediction on about 225K RVQ-text records, mixed with biomedical literature, already in instruction-response format. All LLM weights and the new embeddings are trained.
2. **Multi-task SFT:** full fine-tuning on evidence-first CoT conversations, with the loss only on the assistant's tokens and with sampling weights balanced across task families.
3. **RL with verifiable rewards (GSPO):** sequence-level importance ratios with very tight asymmetric clipping and no KL penalty. Mixed multi-task RL caused a see-saw between tasks, so the paper uses multi-teacher on-policy distillation (MOPD): task experts are trained separately with GSPO, distilled offline into one student with a clipped forward KL, and then refined online with a reverse-KL teacher signal plus the outcome reward. Each stage ends by averaging the five best checkpoints.

### 3.4 Reward design

- **Answer judge:** a frozen LLM (Qwen3-30B-A3B) places the prediction in one of seven Cell Ontology categories (exact, more specific, less specific, wrong branch, vague, wrong lineage, unrelated), scored in [−1, 1]. A parent term like "B cell" for a naive B cell is therefore not scored as fully wrong.
- **Gated reasoning score:** reasoning is judged on independence, counterfactual robustness, causal sufficiency, granularity and consistency, but only when the answer is at least partly correct, so plausible reasoning cannot rescue a wrong answer. Format and anti-hacking gates penalise listing markers without committing to a call and copying the prompt.
- **Fact verification:** the reasoning is split into atomic claims, which are checked against marker, pathway and disease-gene knowledge bases. Refuted or uncertain claims are penalised in proportion to their salience, so padding with filler sentences does not dilute the penalty. A sigmoid gate on the task reward switches the fact term on only as accuracy rises.

## 4. Results

Evaluation uses eight held-out ScBank datasets (11,914 cells, 12 tissues, 5 diseases, 106 cell types) and an offline DeepSeek-chat judge that is separate from the training judge, with accuracy thresholded on the judge's score. RVQ-Alpha numbers are pass@8.

| Task | Post-SFT | Post-RL |
|---|---|---|
| Single-cell annotation, in-distribution | 85.3% | 89.1% |
| Single-cell annotation, OOD immune datasets | 70.7% | 82.8% |
| Rare cell type (neuroblastoma) | 36.1% | 65.0% |
| Average across 8 tissues | 72.4% | 83.6% |
| Population cell type classification | 16.8% | 78.0% |
| Population disease state (COVID-19) | 33.1% | 66.2% |
| Population tissue identification | 42.5% | 71.3% |

- **Against other models** on the eight datasets (LangCell, Cell-o1, C2S-Scale Gemma-2 2B; baselines at pass@1), RVQ-Alpha is best on four datasets and worse on four: Cell-o1 wins one and C2S-Gemma2-2B wins three, reaching 96.0% on one dataset. LangCell is weakest everywhere. C2S-Gemma2-2B also has the lower ontology distance (LCAD) on four datasets.
- **Errors after RL are closer in the ontology:** on neuroblastoma, mean LCAD falls from 5.2 to 2.8.
- **Ablations:** removing the evidence-first constraint costs 8.3 points of single-cell accuracy and raises hallucinated claims from 4.2% to 23.7%. Removing fact verification costs 6.5 points of OOD accuracy and gives 41% more predictions more than 5 ontology edges away.
- **Tokenizer:** with (8, 32), 52% of the codes are used, and an analysis of 100K cells suggests that early codebooks split major lineages while later ones track states, functional programmes and pathways.
- **Pass@k on population tasks:** accuracy rises steadily with k, reaching 90.0% for tissue and 88.0% for cell type at k = 16.

## 5. Related work

- [CellTok](celltok.md) is the closest system: VQ-VAE cell tokens in a Qwen vocabulary, trained with SFT only. RVQ-Alpha replaces the single shared codebook with residual codebooks, uses 10 instead of 34 tokens per cell and adds RL, but gives no numerical comparison because CellTok weights were not released.
- [Cell2Sentence](cell2sentence.md) and [C2S-Scale](c2s-scale.md) represent cells as gene-name text. RVQ-Alpha's evidence-first answers bring gene names back as reasoning rather than input, and the 2B C2S-Scale model remains a strong baseline that wins several datasets.
- [CellHermes](cellhermes.md) and [InstructCell](instructcell.md) are other routes to an LLM that reads cells (as text, or through a projector), whereas RVQ-Alpha puts cells into the vocabulary.
- [LangCell](langcell.md) is the encoder-plus-text-matching baseline, and the paper's results show the gap to generative LLM annotators.

## 6. Limitations and open questions

- Eight codes for about 20,000 genes discard fine expression detail. The method suits classification better than quantitative tasks such as fold-change prediction.
- Perturbation and expression generation are listed as task families, and a perturbation expert appears in the MOPD description, but the main text reports no generation or perturbation results, and the RL runs listed are tissue, disease and heterogeneous cell type only.
- Accuracies come from an LLM judge with chosen thresholds, at pass@8 against pass@1 baselines, from a single seed. The paper itself says this favours RVQ-Alpha.
- The 83.6% average and the per-dataset accuracies in the cross-model figure (mostly 35% to 81%) are hard to reconcile from the main text; the evaluation settings may differ.
- Token-saving claims vary (3.4× fewer than CellTok, "about 60%" or "10 to 50×" fewer than text), depending on the reference.
- Held-out evaluation is by dataset, not leave-one-tissue-out or strictly by donor, and the cell type labels are shared with training. Population tasks are limited to 48 cells, and disease classification mostly collapses to "healthy".
- Reward computation is dominated by repeated LLM-judge calls. Neither model weights nor a code URL appear in the paper (it mentions releasing benchmark-generation code).
