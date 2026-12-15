---
node: CancerFoundation
status: done
filled: 2026-12-14
---

# CancerFoundation

> A small scGPT-style foundation model (10.8M parameters) trained only on about one million malignant cells, using tissue- and technology-aware oversampling and technology-conditioned decoding to counter dataset imbalance; it argues that a focused model can beat much larger general ones on cancer tasks.

| At a glance | |
|---|---|
| Architecture | Transformer encoder without positional encoding: 6 layers, embedding 256, hidden 512; scGPT-like masked attention where unmasked tokens cannot attend to masked ones |
| Input | Gene tokens from ~29k tissue-relevant HVGs + scGPT-style binned expression (two-layer MLP value embedding); a mix of expressed and non-expressed genes per cell; `<cls>` token |
| Objective | Masked expression prediction (25/50/75% masked), MSE, with the decoder conditioned on a sequencing-technology embedding; a parallel `<cls>`-based reconstruction loss |
| Parameters | 10.8M |
| Training data | ~1M malignant cells from the Curated Cancer Cell Atlas: ~1,500 tumours, over 112 studies, 46 cancer types |

## 1. Problem and motivation

Existing single-cell foundation models (scGPT, UCE, scFoundation) are trained mostly on non-malignant cells, largely blood. Malignant cells carry features such as copy-number alterations and cancer-specific transcriptional states that are rare in normal cells, and in tumour data malignant cells tend to cluster by patient rather than by state. The authors asked whether a model trained only on malignant cells could represent cancer heterogeneity better, and whether it could do so with much less data and compute. A second problem is imbalance: in their corpus, breast cancer is 20.4% of cells while liver and biliary is 0.43%, and 10x Genomics accounts for 87.9% of cells, while brain tumours rely more on SmartSeq2.

## 2. Core idea

1. **Domain focus over scale.** Train on malignant cells only (CNA status inferred with InferCNV to separate malignant from non-malignant cells), accepting a corpus about 50 times smaller than general models use, and a model 5–60 times smaller.
2. **Correct the data imbalance at two levels.** Oversample anatomic sites in tiers (20%, 40%, ...) rather than to full parity, and within each site oversample minority technologies with a cap of 10×. In the loss, feed a technology embedding to the expression decoder (domain-invariant training, DIT) so that technology effects are explained by the decoder rather than stored in the representation.
3. **Sample non-expressed genes too.** scGPT samples input genes only from the expressed set; CancerFoundation fills the fixed-length input with a mixture of expressed and non-expressed genes, since absence of expression is also informative.

## 3. Method

### 3.1 Overview

```text
malignant cell (CCCA; site/technology-stratified oversampling)
   │  choose M genes: part expressed, part non-expressed (from ~29k HVGs)
   │  bin expression (scGPT scheme); mask 25/50/75% of values (→ −1)
   ▼
emb_gene(g) + MLP(bin)  + <cls>
   ▼
6-layer transformer (no positional encoding; unmasked tokens do not attend to masked)
   ├── gene output h_n ‖ emb_tech ──► MLP ──► masked expression (MSE)
   └── h_cls ‖ emb_gene(g_n) ‖ emb_tech ──► MLP ──► expression (MSE)
```

### 3.2 Downstream use

- **Zero-shot integration**: cell embeddings on an unseen dataset, no fine-tuning.
- **Drug response**: following scFoundation's setup, the transcriptome MLP of DeepCDR is replaced by the foundation model's embedding of bulk cell-line expression (CCLE/GDSC), and IC50 is predicted.
- **Survival prediction (new task)**: embeddings of TCGA bulk RNA-seq (1,199 most expressed genes per cancer type) are fed to a ridge-regularised Cox model.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot integration | Neftel glioblastoma (SmartSeq2; four states NPC-, OPC-, AC-, MES-like) vs scGPT, scGPT (cancer), scVI | Best biological conservation; the only model that separates all four states, while scGPT (cancer) confuses MES-like with AC-like; batch-correction scores similar among foundation models; scVI best at batch removal but overcorrects |
| Drug response, unseen cell lines | DeepCDR framework, CCLE + GDSC | Beats DeepCDR on all cancer types; comparable or better than scFoundation except stomach adenocarcinoma (absent from training); e.g. Lapatinib Pearson R from 0.08 (scFoundation) to 0.95 |
| Drug response, unseen drugs | Held-out drugs excluded also from early stopping | Higher Pearson R with lower variance than scFoundation and DeepCDR |
| Survival (TCGA, 21 cancer types) | Ridge Cox on embeddings, C-index over 25 folds | Most foundation models do not significantly beat a gene-expression baseline; CancerFoundation matches or beats scGPT variants on well-represented types (notably GBM, LUSC) but underperforms the baseline on types with little or no training data |
| Ablation | Brain-only model with SmartSeq2 reduced to 4%; full pan-cancer model without RO and DIT | Random oversampling clearly improves biological conservation, DIT less so; without both, the pan-cancer model also fails to separate MES-like from AC-like |

The most useful finding is methodological: when re-running scFoundation's drug-response benchmark, the authors found that scFoundation used early stopping on the unseen-drug set (leakage). Once that is removed, scFoundation's reported gap between chemotherapy and targeted drugs disappears. The survival result is an honest negative: foundation-model embeddings of bulk data mostly do not beat the raw expression baseline.

Cautions: integration is shown on essentially one glioblastoma dataset in the main text, and the authors themselves note that the gain cannot be attributed only to training on malignant cells, because the architecture and sampling differ from scGPT; the ablation points to oversampling and DIT as the main drivers on this SmartSeq2 dataset.

## 5. Related work

- **[scGPT](scgpt.md)**: CancerFoundation inherits gene tokens, value binning and the masked-attention generative objective, and compares against both scGPT and its pan-cancer variant (5M malignant and non-malignant cells).
- **[scFoundation](scfoundation.md)**: provides the drug-response protocol (DeepCDR with foundation-model features); CancerFoundation re-evaluates it with the leakage removed.
- **[UCE](uce.md)**: a contrast in scale and design (650M parameters, protein-embedding gene tokens, expressed/not-expressed prediction only).

## 6. Limitations and open questions

- Performance depends on how well a cancer type is represented in the training data; the survival analysis shows clear failures on under-represented types, and drug prediction is weaker for stomach adenocarcinoma.
- Restricting to malignant cells means the model cannot represent the tumour microenvironment, which matters for many cancer questions.
- The integration benchmark in the main text is a single dataset; how much of the gain comes from domain focus versus oversampling/DIT and the hybrid gene sampling is not fully separated.
- The exact ratio of expressed to non-expressed genes in the hybrid sampling, the maximum sequence length and the training budget are not given in the main text.
- Training data are available only on request, which limits reproduction.
