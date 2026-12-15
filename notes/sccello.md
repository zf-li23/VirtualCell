---
node: scCello
status: done
filled: 2026-12-14
---

# scCello

> A Geneformer-style transcriptome foundation model whose pretraining adds two Cell Ontology losses, one pulling cells toward their cell-type embedding and one making cell-cell similarity follow ontology-graph proximity, so the embedding space carries the cell-type taxonomy and supports zero-shot classification of unseen cell types.

| At a glance | |
|---|---|
| Architecture | Transformer encoder (Geneformer configuration, [CLS] cell embedding) plus learned cell-type embeddings |
| Input | Rank-value-encoded gene tokens (25,424-gene vocabulary, context 2,048), each cell tagged with a Cell Ontology ID |
| Objective | Masked gene prediction + supervised contrastive cell-type coherence + regularizer + ontology relational alignment (Personalized PageRank similarities) |
| Parameters | about 10.7M |
| Training data | 22M human cells from CELLxGENE with 398 cell types; 4 A100 GPUs for 2 days |

## 1. Problem and motivation

Transcriptome foundation models (Geneformer, scGPT and others) pretrain on cells as independent samples with masked or generative objectives. Most large atlases already carry curated cell-type labels mapped to the Cell Ontology, a directed acyclic graph of "is a subtype of" relations, and that taxonomy goes unused. The authors argue that injecting it during pretraining yields more biologically meaningful representations, while the model stays general purpose for zero-shot and fine-tuning use. In particular, a model aware of ontology structure should be able to place cell types it has never seen.

## 2. Core idea

Supervise at three levels at once.

- **Gene level**: standard masked gene prediction on rank-ordered gene tokens, as in Geneformer.
- **Intra-cellular level**: a supervised contrastive loss pulls each cell embedding `z_i` toward a learned embedding `h_c` of its own cell type and away from other types. A regularizer ties the cell-type space to the cell space through a shared linear map.
- **Inter-cellular level (the key piece)**: ontology similarity between cell types is computed with Personalized PageRank on the undirected ontology graph and passed through a thresholded non-linearity. For a target cell `i` and another cell `j` in the batch, every cell `k` whose type is less ontology-similar to `i` than `j`'s type serves as a negative in an InfoNCE-style loss. The ranking of embedding similarities is pushed to match the ranking of ontology similarities. Cells of ancestor types are explicitly left out of the negatives, since they are distant in PPR terms but belong to the same broad category.

Because embeddings are trained to respect graph proximity, a new cell's similarity profile over known types can be matched against an unseen type's ontology profile over the same known types. That is how novel types are classified without fine-tuning.

## 3. Method

### 3.1 Overview

```text
cell counts ─► normalise (total count, gene median factors) ─► rank genes ─► [CLS] g1 g2 ... (≤2048)
                                                                                   │
                                                                     Transformer encoder
                                                                   ┌───────────────┴────────────────┐
                                                           masked tokens                     z_i ([CLS])
                                                                │                                  │
                                                              L_MGP          L_Intra (z_i vs h_c) + L_Reg
                                                                             L_Inter (z_i·z_j ranked by PPR(c_i,c_j))
Cell Ontology DAG ─► undirected ─► Personalized PageRank ─► sim(c_i,c_j) ──────────┘
```

### 3.2 Ontology relational alignment

The paper calls this loss the most important part of the model. PPR is chosen because it accounts for both direct edges and wider subgraph structure and is robust to degree variation. The threshold on PPR scores is a tunable hyperparameter. An appendix argues that graph-propagation alternatives would need about 7 propagation layers to cover the ontology diameter of 18 and would risk over-smoothing. All four losses are summed with equal weight.

### 3.3 Novel cell type classification protocol

1. Represent each of the 398 known types by the mean embedding of its cells, taken from a 10% subset of the pretraining data. The same protocol is applied to every baseline model.
2. For a query cell, compute the vector of cosine similarities to all known types.
3. For each unseen type, compute the vector of raw PPR scores to all known types.
4. Predict the unseen type whose vector has the highest Spearman correlation with the query's vector.

### 3.4 Training setup

The setup reuses Geneformer's gene vocabulary, normalisation and rank-value encoding, with a 15% BERT-style masking scheme. The model was trained for 40,000 steps with an effective batch size of 192. The data come from CELLxGENE, with one in-distribution test set and six out-of-distribution test sets: unseen cell types, unseen tissues and unseen donors, two datasets each.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Zero-shot cell type clustering | Louvain on embeddings, ID set plus 6 OOD sets, against Geneformer, scGPT, scTab, UCE, Raw, Seurat, Harmony and scVI | +16.1% AvgBio on the ID set and +12.1% average AvgBio across the OOD sets over the best baseline; on the unseen-donor sets AvgBio was above 0.6 while most methods scored 0.45–0.55 |
| Fine-tuned classification | ID set, against fine-tuned Geneformer, scGPT and scTab plus scANVI | Up to +25.9% Macro F1 over the best baseline; even scCello without fine-tuning beat the fine-tuned baselines |
| Novel cell type classification | OOD cell-type sets, 10% to 100% of held-out types, 20 samplings | 76.8% accuracy with 9 novel types and 33.5% with 87 novel types, well ahead of the other models |
| Marker gene prediction | In-silico knockout embedding shift; GSE96583 and GSE130148; CellMarker2 / PanglaoDB labels | +1.8% average AUROC over the second-best method |
| Cancer drug response | Frozen embeddings plugged into DeepCDR to predict IC50 | Top 3 together with scGPT and UCE; +7.4% PCC over plain DeepCDR |
| Batch integration | scGPT protocol on 7 datasets | Best on 3 of 7 and comparable on another 3 |
| Ablation | Remove `L_Inter` | Novel-type accuracy falls by 56.1% and Macro F1 by 65.3% |

The finding worth keeping is that a small model (about 10.7M parameters, up to 60× smaller than UCE) can beat much larger foundation models on cell-identity tasks once the label taxonomy is built into pretraining. The ablated variants (MGP only, Sup only, MGP+Sup) share the same implementation, which makes the ontology loss's contribution reasonably clean. Keep some caution, though. Much of the evaluation is on cell-type tasks, which is exactly what the supervision targets, and the test sets are carved from the same CELLxGENE source as the training data. Some baselines see no labels at all during pretraining, so this is partly a comparison of supervised with self-supervised models.

## 5. Related work

- **[Geneformer](geneformer.md)**: scCello adopts its vocabulary, rank-value encoding, masked-gene objective and roughly its model size, and adds ontology-aware supervised losses on top.
- **[Scimilarity](scimilarity.md)**: also uses Cell Ontology relations for supervision, but only to sample triplets (excluding ancestor–descendant pairs) in an MLP metric-learning model. scCello encodes graded graph proximity and keeps a masked-gene foundation-model objective.
- **[scTab](https://doi.org/10.1038/s41467-024-51059-5)**: large-scale supervised cell-type pretraining on CELLxGENE, which scCello compares against. scCello's supervision is relational (ontology structure), not flat classification.
- **[UCE](uce.md)**: a much larger zero-shot embedding model used as the main baseline. UCE wins one OOD cell-type clustering set, but scCello leads on most other tasks at a fraction of the size.

## 6. Limitations and open questions

- Human only, and tied to a fixed ontology snapshot. The authors note the ontology keeps changing and that continual updating without retraining is future work.
- Pretraining needs Cell Ontology labels, so unlabeled data cannot feed the supervised losses, and label noise in CELLxGENE propagates into the embedding geometry.
- Marker gene prediction by in-silico knockout also flags housekeeping genes and master regulators, a caveat the authors acknowledge.
- Novel-type classification depends on the unseen type sitting close to known types in the ontology graph. How it behaves for types far from any training type, or for cell states not in the ontology, is not tested.
- Scaling the model up is left for future work, so whether the ontology losses keep helping at foundation-model scale is unknown.
