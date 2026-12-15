---
node:
status: draft
---

<!--
Writing guide (`vc.py new` strips this comment from new notes):
- English is the source language. Every note has a Chinese counterpart notes/<id>.zh.md with the same structure.
- Paper title, venue, year and code link are shown by the site; do not repeat them here.
- The paper is the primary source. Read code only when it clarifies the method; no file paths or line numbers.
- Delete any subsection you have nothing to say about; never leave one empty. All six top-level sections are required.
- Never invent numbers. If something is missing or unclear in the paper, say so in "Limitations and open questions".
-->

# [Model name]

> One sentence: what problem it solves and the key idea it uses.

<!--
At a glance: keep all five rows. When the paper does not give a value, write "not reported".
Parameters: list each released variant (e.g. "70M (base), 1B (large)"); write "no training (uses <model>)" for methods built on a frozen model.
Training data: cells, species, sources; add compute only if the paper states it.
-->

| At a glance | |
|---|---|
| Architecture | e.g. Transformer encoder / GNN / fine-tuned LLM / contrastive dual encoder |
| Input | e.g. gene tokens + binned expression; cell sentences; spatial neighbourhood graph |
| Objective | e.g. masked expression prediction / autoregressive generation / contrastive alignment |
| Parameters | e.g. 50M; not reported; no training (uses GPT-3.5 embeddings) |
| Training data | e.g. 33M human cells from CELLxGENE |

## 1. Problem and motivation

Where did earlier methods fall short, and what did the authors set out to achieve?

## 2. Core idea

Explain the one or two ideas that matter most, and why they work.

## 3. Method

<!--
Use 2–5 subsections that fit the model. Common choices: Input representation, Architecture, Pretraining,
Fine-tuning / RL, Inference and usage. Start with an ASCII overview of the data flow.
-->

### 3.1 Overview

```text
Draw the data flow from input to output as an ASCII diagram, labelling the key modules.
```

### 3.2 [Key module or design choice]

### 3.3 [Training]

## 4. Results

<!--
One row per benchmark task or case study. "Compared with" names the baselines, so readers can judge how strong
the comparison is. If a result is only shown in a figure, describe it qualitatively and add "(figure only)".
-->

| Task / case | Compared with | Result |
|---|---|---|
| | | |

What is the finding most worth remembering? Which conclusions deserve caution (weak baselines, few datasets, etc.)?

## 5. Related work

<!--
Only the few works with a clear lineage or contrast. Every bold name must be a link:
tree models link to their note ([scGPT](scgpt.md)); other works link to the paper (DOI preferred, else arXiv).
Separate several works in one bullet with " / ". Works missing a link can be added to scripts/refs.json and
filled in with `vc.py link`; `vc.py sync` reports any bold name without a link.
-->

- **[Model A](a.md)**: this model inherits its …, and improves …
- **[Model B](https://doi.org/...)**: a contemporaneous alternative; the difference is …

## 6. Limitations and open questions

Known limitations, where the model fits, and questions that remain unclear after reading.
