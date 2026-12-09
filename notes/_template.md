---
node:
status: draft
code_url:
---

<!--
Writing guide (HTML comments are not rendered on the site):
- English is the source language. Every note has a Chinese counterpart notes/<id>.zh.md with the same structure.
- Paper title, venue and year are shown by the site from the upstream list; do not repeat them here.
- The paper is the primary source. Read code only when it clarifies the method; no file paths or line numbers.
- Choose the subsections of "Method" to fit the model: not every model has tokenization or pretraining.
- Delete any subsection you have nothing to say about; never leave one empty. All six top-level sections are required.
- Link other notes as [scGPT](scgpt.md); the site turns it into an in-site link.
- If something could not be verified, say so in "Limitations and open questions" rather than guessing.
-->

# [Model name]

> One sentence: what problem it solves and the key idea it uses.

| At a glance | |
|---|---|
| Architecture | e.g. Transformer encoder / GNN / fine-tuned LLM / contrastive dual encoder |
| Input | e.g. gene tokens + binned expression; cell sentences; spatial neighbourhood graph |
| Objective | e.g. masked expression prediction / autoregressive generation / contrastive alignment |
| Scale | parameters · training data (cells, species, sources) |

## 1. Problem and motivation

Where did earlier methods fall short, and what did the authors set out to achieve?

## 2. Core idea

Explain the one or two ideas that matter most, and why they work.

## 3. Method

### 3.1 Overview

```text
Draw the data flow from input to output as an ASCII diagram, labelling the key modules.
```

### 3.2 [Key module or design choice]

### 3.3 [Training]

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| | | |

What is the finding most worth remembering? Which conclusions deserve caution (weak baselines, few datasets, etc.)?

## 5. Related work

Only the few works with a clear lineage or contrast, and what the relationship is:

- **[Model A](a.md)**: this model inherits its …, and improves …
- **Model B**: a contemporaneous alternative; the difference is …

## 6. Limitations and open questions

Known limitations, where the model fits, and questions that remain unclear after reading.
