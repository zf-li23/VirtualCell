# 笔记撰写计划

> 论文清单与分类以上游 [awesome-foundation-model-single-cell-papers](awesome-foundation-model-single-cell-papers/README.md) 为准，
> 当前覆盖情况见网站总览页或 `python scripts/sync.py` 的输出。新建笔记：`python scripts/new_note.py <模型名>`。

## ✅ 已完成

- 优先级 S / A / B / C / D 共 34 篇（以及更早的基础模型笔记），合计 70 篇 done 笔记
- 2026-12：按上游分类体系重构目录；删除 115 个空模板（论文信息改由上游清单提供）

---

## 🆕 优先级 E — 下一步推荐（基于上游论文清单对比）

经过对上游清单 [`awesome-foundation-model-single-cell-papers`](awesome-foundation-model-single-cell-papers/README.md) 的全面对比，以下是我们尚未覆盖但值得优先收集的重要项目：

### E1 — FM 基础模型（有代码仓库，推荐优先）

| # | 工作 | 发表 | 理由 |
|---|------|------|------|
| 1 | **GeneJepa** 🆕 | bioRxiv 2025 | 转录组的预测世界模型，概念新颖 |
| 2 | **Stack** 🆕 | bioRxiv 2026 | In-Context Learning 单细胞范式 |
| 3 | **PULSAR** 🆕 | bioRxiv 2025 | 多尺度多细胞生物学基础模型 |
| 4 | **CAPTAIN** | bioRxiv 2025 | 多模态 RNA + 蛋白（BMS） |
| 5 | **ChromFound** 🆕 | NeurIPS 2025 | 染色质可及性通用 FM |
| 6 | **scConcept** 🆕 | bioRxiv 2025 | 对比预训练，技术无关表示 |
| 7 | **Cell-GraphCompass** 🆕 | NSR 2024 | 图结构基础模型 |
| 8 | **Bidirectional Mamba** 🆕 | bioRxiv 2025 | Mamba 架构进单细胞 |
| 9 | **scHyena** 🆕 | bioRxiv 2023 | Hyena 架构全长度 RNA |
| 10 | **SCARF** 🆕 | BioRxiv 2025 | scATAC + scRNA 联合 FM |
| 11 | **EpiFoundation / EpiAgent** | bioRxiv 2025 | 表观基因组 FM |
| 12 | **xTrimoGene** | NeurIPS 2023 | 高效表示学习 |
| 13 | **Scaling Dense Representations** 🆕 | bioRxiv 2024 | 全转录组尺度上下文 |
| 14 | **GeneCompass** | Cell Res 2024 | 知识引导跨物种 FM |
| 15 | **CancerFoundation** | bioRxiv 2024 | 耐药机制解密 |

### E2 — FM + LLM（LLM 辅助单细胞分析）

| # | 工作 | 发表 | 理由 |
|---|------|------|------|
| 1 | **OKR-Cell** 🆕 | bioRxiv 2026 | 开放世界知识辅助跨模态预训练 |
| 2 | **spEMO** 🆕 | Nat Biomed Eng 2026 | 多模态空间 + 病理分析 |
| 3 | **CellHermes** 🆕 | bioRxiv 2025 | 多模态组学理解 |
| 4 | **TISSUENARRATOR** 🆕 | bioRxiv 2025 | 空间转录组 + LLM 生成 |
| 5 | **scReader** | arXiv 2024 | LLM 解读 scRNA-seq |
| 6 | **sciLaMA** | ICML 2025 | LLM 先验知识注入 |
| 7 | **TEDDY** 🆕 | ICML Workshop 2025 | 基础模型家族 |
| 8 | **Scaling LLM for sc** | bioRxiv 2025 | LLM 扩展到单细胞 |

### E3 — 扰动预测与评估

| # | 工作 | 发表 | 理由 |
|---|------|------|------|
| 1 | **STATE** 🆕 | bioRxiv 2025 | Arc Institute，跨条件扰动预测 |
| 2 | **scFME (PertEval)** 🆕 | ICML 2024 | 扰动预测方法评估 |
| 3 | **Diffusion Debiasing** 🆕 | PNAS 2025 | 扩散模型去偏扰动预测 |
| 4 | **SpatialProp** 🆕 | bioRxiv 2025 | 空间扰动建模 |
| 5 | **In Silico Discovery** | Nat Comput Sci 2025 | 大规模扰动发现（已有模板） |

### E4 — 基准与评估（新增批评/评估论文）

| # | 工作 | 发表 | 理由 |
|---|------|------|------|
| 1 | **Systematic Comparison of Perturbation Models** 🆕 | bioRxiv 2026 | 最全面扰动模型对比 |
| 2 | **Unified Framework for Benchmarking scFMs** 🆕 | bioRxiv 2026 | scFM 统一部署与基准 |
| 3 | **Defining Open Problems in sc Analysis** 🆕 | Nat Biotech 2025 | 单细胞开放问题定义 |
| 4 | **Benchmarking Perturbation Algorithms** 🆕 | Nat Methods 2025 | 可泛化扰动预测基准 |
| 5 | **Batch Effects Remain Barrier** 🆕 | bioRxiv 2025 | **关键发现**——批次效应仍是根本障碍 |
| 6 | **Deep Learning Models Do Outperform** 🆕 | bioRxiv 2025 | 对 PCA still rules 的反驳 |
| 7 | **BMFM-RNA** 🆕 | arXiv 2025 | 开放转录组 FM 构建框架 |
| 8 | **AnnDictionary** | Nat Comms 2025 | LLM 注释基准（已有模板） |

### E5 — 虚拟细胞

| # | 工作 | 发表 | 理由 |
|---|------|------|------|
| 1 | **Virtual Cells: Predict, Explain, Discover** 🆕 | bioRxiv 2025 | 虚拟细胞新纲领 |
| 2 | **The Virtual Cell** 🆕 | Nat Methods 2025 | 同一方向的方法论文 |
| 3 | **AI Virtual Organoids (AIVO)** 🆕 | Bioactive Materials 2026 | 前沿交叉方向 |
| 4 | **Virtual Cell Challenge** 🆕 | Cell 2025 | Arc Institute 基准竞赛 |

---

> 📌 下一步建议从 E1 和 E4 入手（有代码仓库的模型 + 高影响力的批评/基准论文）。部分条目已有笔记（如 STATE、GeneCompass、xTrimoGene、EpiAgent、Virtual Cell Challenge、The Virtual Cell），可在网站上核对。
