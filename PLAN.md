# 笔记撰写计划

> 目标：为上游演化树（[figs/evo_tree.png](awesome-foundation-model-single-cell-papers/figs/evo_tree.png)）上的 **85 个模型**各写一篇深度笔记，树之外的论文不写。
> 新建笔记：`python scripts/new_note.py <节点名>`；查看最新待写清单：`python scripts/new_note.py --todo`。
> 每写完一篇，把 frontmatter 的 `status` 改为 `done` 并运行 `python scripts/sync.py`，网站上的节点会变成实心。

当前进度：**31 / 85**（2026-12-09）。下表按分支 → 模态 → 时间排列，勾选框可随手标记。

## LLM Enhanced（LLM 增强）

### scRNA-seq + Text · `notes/scfm/llm-based/`

- [ ] **GenePT** — [2025 Nature Biomedical Engineering](https://www.nature.com/articles/s41551-024-01284-6)
- [ ] **InstructCell** — [2025 arXiv](https://arxiv.org/abs/2501.08187)
- [ ] **CellWhisperer** — [2025 Nature Biotechnology](https://www.nature.com/articles/s41587-025-02857-9)
- [ ] **scMMGPT** — [2026 KDD](https://doi.org/10.1145/3770855.3819031)
- [ ] **C2S-Scale** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.04.14.648850)
- [ ] **CellHermes** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.11.07.687322v1)
- [ ] **RVQ-Alpha** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.04.20.719773v1)

### Spatial Transcriptomics + Text · `notes/scfm/llm-based/`

- [ ] **TissueNarrator** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.11.24.690325v1)

## Multi Modality（多模态）

### scRNA-seq + Perturbation · `notes/scfm/multimodal-perturbation/`

- [ ] **PerturbGen** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.03.04.709254v1)
- [ ] **X-Cell** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.03.18.712807v1)
- [ ] **SCALE** — [2026 arXiv](https://arxiv.org/abs/2603.17380)

### scRNA-seq + scATAC-seq · `notes/scfm/multimodal-omics/`

- [ ] **PertFormer** — [2024 bioRxiv](https://www.biorxiv.org/content/10.1101/2024.12.19.629561v2)
- [ ] **SCARF** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.04.07.647689v1)
- [ ] **CLM-X** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.02.17.704943v1)

### scRNA-seq + Proteomics · `notes/scfm/multimodal-omics/`

- [ ] **scTranslator** — [2025 Nature Biomedical Engineering](https://www.nature.com/articles/s41551-025-01528-z)
- [ ] **scLinguist** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.09.30.679123v1)

### scRNA-seq + scATAC-seq + Proteomics · `notes/scfm/multimodal-omics/`

- [ ] **HoloCell** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.06.07.730684v1)

### Spatial Transcriptomics · `notes/scfm/multimodal-spatial/`

- [ ] **ST-Align** — [2026 ICLR Workshop](https://openreview.net/forum?id=EWzPy228cM)
- [ ] **stFormer** — [2026 Cell Reports Methods](https://doi.org/10.1016/j.crmeth.2026.101612)
- [ ] **STPath** — [2025 NPJ Digital Medicine](https://www.nature.com/articles/s41746-025-02020-3)
- [ ] **SToFM** — [2025 ICML](https://arxiv.org/abs/2507.11588)
- [ ] **HEIST** — [2026 ICLR](https://openreview.net/forum?id=lK82jpa8jr)
- [ ] **AIDO.Tissue** — [2025 ICML Workshop](https://openreview.net/forum?id=ywMEiJyV0m)
- [ ] **SpaFoundation** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.08.07.669202v1)
- [ ] **STORM** — [2026 arXiv](https://arxiv.org/abs/2604.03630)
- [ ] **SQUALL** — 上游清单未收录
- [ ] **xVERSE** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.04.12.718016v1)
- [ ] **SpatialFusion** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.03.16.712056v1)

### Spatial Proteomics · `notes/scfm/multimodal-spatial/`

- [ ] **KRONOS** — [2025 arXiv](https://arxiv.org/abs/2506.03373)

## Unimodality（单模态）

### scRNA-seq · `notes/scfm/unimodal-scrna/`

- [ ] **tGPT** — [2023 iScience](https://www.cell.com/iscience/fulltext/S2589-0042(23)00613-2)
- [ ] **Exceiver** — [2022 NeurIPS Workshop](https://arxiv.org/abs/2210.14330)
- [ ] **CellLM** — [2023 bioRxiv](https://arxiv.org/pdf/2306.04371.pdf)
- [ ] **Scimilarity** — [2025 Nature](https://www.nature.com/articles/s41586-024-08411-y)
- [ ] **scHyena** — [2023 bioRxiv](https://arxiv.org/abs/2310.02713)
- [ ] **Cell-GraphCompass** — [2025 National Science Review](https://academic.oup.com/nsr/article/12/10/nwaf255/8172492)
- [ ] **scCello** — [2024 NeurIPS](https://neurips.cc/virtual/2024/poster/94537)
- [ ] **Geneformer-V2** — [2026 Nature Computational Science](https://www.nature.com/articles/s43588-026-00972-4)
- [ ] **GeneMamba** — [2026 IJCNN](https://doi.org/10.1109/IJCNN69854.2026.11728763)
- [ ] **AIDO.Cell** — [2024 NeurIPS Workshop](https://openreview.net/forum?id=x9uqoYNUbZ)
- [ ] **CancerFoundation** — [2024 NeurIPS Workshop](https://openreview.net/forum?id=ofcL9aXxp6)
- [ ] **RegFormer** — [2026 Nature Communications](https://www.nature.com/articles/s41467-026-72198-x)
- [ ] **Teddy** — [2025 ICML Workshop](https://openreview.net/forum?id=rNkmDLOl6x)
- [ ] **scConcept** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.10.14.682419v1)
- [ ] **PULSAR** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.11.24.685470v1)
- [ ] **ScDiVa** — [2026 ICML](https://openreview.net/forum?id=Sm7NhztxlA)
- [ ] **STACK** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.01.09.698608v1)
- [ ] **CellVQ** — [2026 Nature Communications](https://www.nature.com/articles/s41467-026-70071-5)
- [ ] **Lingshu-Cell** — [2026 arXiv](https://arxiv.org/abs/2603.25240)
- [ ] **MaxToki** — [2026 bioRxiv](https://www.biorxiv.org/content/10.64898/2026.03.30.715396v1)

### scATAC-seq · `notes/scfm/unimodal-scatac/`

- [ ] **GET** — [2025 Nature](https://www.nature.com/articles/s41586-024-08391-z)
- [ ] **EpiFoundation** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.02.05.636688v2)
- [ ] **CLM-Access** — [2026 AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/37046)
- [ ] **ChromFound** — [2025 NeurIPS](https://arxiv.org/abs/2505.12638)
- [ ] **Atacformer** — [2025 bioRxiv](https://www.biorxiv.org/content/10.1101/2025.11.03.685753v1)

## 已完成笔记的后续

- 早期笔记多为 90–150 行，可逐步补充「代码结构速览」「关键概念 Q&A」等章节，提升到与 scGPT / Geneformer 同等深度。
