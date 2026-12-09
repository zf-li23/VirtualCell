# 🧬 VirtualCell — 单细胞基础模型演化树笔记

> [OmicsML/awesome-foundation-model-single-cell-papers](https://github.com/OmicsML/awesome-foundation-model-single-cell-papers) 的配套中文学习文档
>
> 以上游的**单细胞基础模型演化树**（`figs/evo_tree.png`）为主线：网站把这棵树重建为可交互的 SVG，
> 树上 85 个模型每个对应一篇深度笔记（点击节点即可阅读）。树之外的论文不写笔记，需要时直接查上游清单。
> Python · conda env: `zf-li23` · ❌ 无 GPU

---

## 📂 项目结构

```
VirtualCell/
├── awesome-foundation-model-single-cell-papers/  # 上游（git submodule）：论文清单 + 演化树原图
├── scripts/
│   ├── evo_tree.json      #    演化树的结构化重建：85 个节点的位置 / 模态 / 是否同行评审，三条主干，时间轴
│   ├── taxonomy.json      #    上游 README 标题 ↔ 本地目录 映射（解析上游清单用）
│   ├── vclib.py           #    公共库：解析上游清单、匹配演化树节点、扫描笔记
│   ├── sync.py            #    生成网站数据 + REPO_MAP.md + 校验
│   └── new_note.py        #    为树上的节点创建笔记
├── notes/                 # 📗 笔记：notes/<上游分类>/<id>/README.md，只包含树上的模型
│   └── scfm/{unimodal-scrna, unimodal-scatac, multimodal-perturbation,
│             multimodal-omics, multimodal-spatial, llm-based}/
├── PLAN.md                # 待写节点清单
├── REPO_MAP.md            # 笔记 ↔ 论文 ↔ 代码仓库（自动生成）
├── docs-viewer/           # 🖥️ 网站 (React + Vite)，GitHub Pages 自动部署
└── repos/ data/ publications/   # 第三方代码 / 数据 / PDF（不入库）
```

### 演化树 ↔ 分类

树的三条主干与节点颜色，恰好对应上游 *Single-Cell Foundation Models* 一节的子分类，笔记目录据此存放（`sync.py` 会校验每个节点在上游的分类与其颜色一致）：

| 主干 | 节点颜色（模态） | 上游分类 → 笔记目录 |
|---|---|---|
| LLM Enhanced | scRNA-seq + Text、Spatial Transcriptomics + Text | LLM-based scFMs → `scfm/llm-based` |
| Multi Modality | scRNA-seq + Perturbation | Transcriptomics and Perturbation → `scfm/multimodal-perturbation` |
| Multi Modality | scRNA-seq + scATAC-seq / + Proteomics / 三者 | Multi-omics: RNA, ATAC and Protein → `scfm/multimodal-omics` |
| Multi Modality | Spatial Transcriptomics、Spatial Proteomics | Spatial, Proteomics and Histology → `scfm/multimodal-spatial` |
| Unimodality | scRNA-seq | scRNA-seq → `scfm/unimodal-scrna` |
| Unimodality | scATAC-seq | scATAC-seq → `scfm/unimodal-scatac` |

---

## 🔗 同步上游

```bash
git submodule update --init                                                  # 首次克隆后
git submodule update --remote awesome-foundation-model-single-cell-papers    # 拉取上游最新
python scripts/sync.py
git add -A && git commit -m "chore: bump upstream"
```

`sync.py` 会报告：演化树节点在上游找不到 / 模态与上游分类不一致、笔记不对应树上任何节点、笔记残留模板文字，
以及**上游演化树图片已更新**——此时对照新图修改 `scripts/evo_tree.json`（增删节点、调整坐标），再运行 `python scripts/sync.py --accept-tree`。

---

## 📝 写笔记

```bash
python scripts/new_note.py --todo          # 查看待写节点（同 PLAN.md）
python scripts/new_note.py GenePT          # 为节点建 draft 笔记，自动放到对应分类、填好论文信息
python scripts/new_note.py --json data/genept.json   # 从结构化 JSON 生成完整笔记（字段见 --example）
python scripts/sync.py                     # 写完后更新网站数据
```

笔记 frontmatter：

```yaml
---
id: scgpt                 # = 目录名，全站唯一，网站 URL 为 ?note=scgpt
title: scGPT              # = 演化树节点名
status: done              # draft（撰写中）| done（已完成）
filled: 2026-05-27
paper: https://www.nature.com/articles/s41592-024-02201-0   # 上游条目链接，用于匹配节点
code_url: https://github.com/bowang-lab/scGPT
upstream: false           # 仅当上游清单未收录该模型时添加（如 SQUALL）
---
```

---

## 🔥 关键论文速览（2023-2025）

### 路线一：单细胞转录组基础模型

| 模型 | 发表 | 参数量 | 架构 | 核心思路 | 推荐 |
|------|------|--------|------|---------|------|
| **Geneformer** | Nature 2023 | 6.5M | Transformer 6层 | 基因按表达量排序做 token | ⭐ 最易上手 |
| **scGPT** | Nature Methods 2024 | ~50M | GPT (Causal) | 基因 pair token，支持多模态 | ⭐ 首选复现 |
| **scFoundation** | Nature Methods 2024 | **3B** | 非对称 AE | 超大模型，引入 GO 先验 | 了解思想 |
| **scBERT** | Nat Mach Intell 2022 | ~110M | BERT | 最早将 BERT 引入单细胞 | 经典必读 |
| **UCE** | Nature 2024 | - | 对比学习 | 跨物种通用细胞嵌入 | 拓展阅读 |

---

## 🗺️ 学习路线

```
第1步（1-2周）：读论文 + 写笔记
  ├─ 在网站的演化树上挑选要精读的模型
  └─ 用 scripts/new_note.py 建笔记

第2步（2-3周）：跑代码
  ├─ scGPT → repos/scGPT/ 下跑通 Tutorial
  └─ Geneformer → repos/Geneformer/ 下跑推理

第3步（1周+）：结合空间组学
  └─ scGPT embedding + squidpy 做空间聚类
```

每篇笔记搞懂这三点：
1. **基因怎么编码成 token？**
2. **怎么训练的？（掩码？预测？对比？）**
3. **怎么用到下游任务？**

---

## ⚙️ 环境

```bash
conda activate zf-li23
```

已有：`scanpy` `squidpy` `spatialdata` `anndata` `pytorch` `jax`

可能要装：
```bash
conda run -n zf-li23 pip install transformers datasets huggingface_hub
```

---

## 🚀 快速开始

```python
# Geneformer（最轻量，几秒钟加载）
from transformers import AutoModel
model = AutoModel.from_pretrained("ctheodoris/Geneformer")  
# 模型只有6.5M参数，CPU完全可跑
```

```bash
# scGPT (已 clone 到 repos/)
cd repos/scGPT
conda run -n zf-li23 pip install -e .
jupyter notebook tutorial/Tutorial.ipynb
```

---

## 📥 常用数据集

| 数据集 | 用途 | 获取 |
|--------|------|------|
| PBMC 3k | 入门测试 | `scanpy.datasets.pbmc3k()` |
| CELLxGENE | 千万级参考 | cellxgene.cziscience.com |
| MERFISH | 空间建模 | vizgen.com |
| 10x Visium | 空间转录组 | squidpy 可加载 |

---

## ✅ 第一步建议

```bash
conda activate zf-li23
cd ~/VirtualCell

# 今天就做：
# 1. 读 Geneformer 论文 → 在 Geneformer/ 写 notes.md
# 2. 或者直接拉 scGPT 代码跑起来
```

---

---

## 🌐 部署到 GitHub Pages

笔记浏览器已适配 GitHub Pages 自动部署，查看详细指南：

- **[docs-viewer/DEPLOY.md](docs-viewer/DEPLOY.md)** — 完整部署指南

快速 4 步上线：

1. 打开 GitHub 仓库 → **Settings** → **Pages** → **Source** 选 `GitHub Actions`
2. `git push origin main`
3. 等 1-2 分钟 GitHub Actions 跑完
4. 访问 `https://<你的用户名>.github.io/VirtualCell/`

本地预览：

```bash
cd docs-viewer
npm install
npm run dev          # 开发 → localhost:5173
BASE=/VirtualCell/ npm run build && npx vite preview  # 预览生产构建
```

---

*最后更新：2026-12-09*
