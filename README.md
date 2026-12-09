# 🧬 VirtualCell — 单细胞基础模型论文笔记

> [OmicsML/awesome-foundation-model-single-cell-papers](https://github.com/OmicsML/awesome-foundation-model-single-cell-papers) 的配套中文学习文档
>
> 论文清单与分类**完全跟随上游**；本仓库为重点论文撰写深度笔记，并提供浏览网站。
> Python · conda env: `zf-li23` · ❌ 无 GPU

---

## 📂 项目结构

```
VirtualCell/
├── awesome-foundation-model-single-cell-papers/  # 上游论文清单（git submodule，唯一权威来源）
├── notes/                 # 📗 笔记，目录结构 = 上游分类
│   ├── _template.md       #    笔记模板
│   ├── scfm/              #    Single-Cell Foundation Models
│   │   ├── unimodal-scrna/geneformer/README.md
│   │   ├── unimodal-scatac/  multimodal-perturbation/  multimodal-spatial/
│   │   └── multimodal-omics/  llm-based/  applications/
│   ├── perturbation/      #    models/ atlases/ benchmarks/
│   ├── virtual-cell/      #    perspectives/ models/
│   ├── datasets/          #    atlases/ multimodal/ formats/
│   ├── benchmarks/        #    evaluations/ privacy/
│   ├── infra/             #    platforms/ agents/ agent-benchmarks/ lab-in-the-loop/
│   ├── surveys/  pathology/  bulk/
├── scripts/
│   ├── taxonomy.json      #    上游标题 ↔ 本地目录 ↔ 中文名 映射
│   ├── vclib.py           #    公共库：解析上游清单、扫描/匹配笔记
│   ├── sync.py            #    生成前端数据 + REPO_MAP.md + 校验
│   └── new_note.py        #    为上游论文创建笔记（自动放到对应分类）
├── REPO_MAP.md            # 笔记 ↔ 论文 ↔ 代码仓库（自动生成）
├── PLAN.md                # 笔记撰写计划
├── docs-viewer/           # 🖥️ 浏览网站 (React + Vite)，GitHub Pages 自动部署
├── repos/                 # 第三方代码仓库（不入库）
└── data/ publications/    # 数据集 / 论文 PDF（不入库）
```

分类对照（与上游 README 的 `##`/`###`/`####` 标题一一对应，见 [scripts/taxonomy.json](scripts/taxonomy.json)）：

| 上游分类 | 本地目录 |
|---|---|
| Single-Cell Foundation Models | `scfm/{unimodal-scrna, unimodal-scatac, multimodal-perturbation, multimodal-spatial, multimodal-omics, llm-based, applications}` |
| Genetic Perturbation: Models, Atlases and Benchmarks | `perturbation/{models, atlases, benchmarks}` |
| Virtual Cell, World Models and Digital Human | `virtual-cell/{perspectives, models}` |
| Pretraining Datasets and Resources | `datasets/{atlases, multimodal, formats}` |
| Benchmarks and Evaluation | `benchmarks/{evaluations, privacy}` |
| Infrastructure, Platforms and AI Agents | `infra/{platforms, agents, agent-benchmarks, lab-in-the-loop}` |
| Surveys and Perspectives | `surveys` |
| Foundation Models for Pathology (related work) | `pathology` |
| Foundation Models for Bulk Transcriptome | `bulk` |

---

## 🔗 同步上游

```bash
# 首次克隆本仓库后拉取 submodule
git submodule update --init

# 拉取上游最新清单，重新生成前端数据并校验
git submodule update --remote awesome-foundation-model-single-cell-papers
python scripts/sync.py          # 上游若调整了某篇论文的分类，会提示；加 --fix 自动移动笔记
git add -A && git commit -m "chore: bump upstream paper list"
```

`sync.py` 会报告：上游新增了 `taxonomy.json` 未覆盖的分类、笔记的论文在上游找不到（改链接/删除）、上游把论文换了分类、done 笔记残留模板文字。

---

## 📝 写笔记

```bash
python scripts/new_note.py scGPT                      # 按模型名/标题关键词在上游清单中查找并建笔记
python scripts/new_note.py "virtual cell" --list      # 列出所有候选，再用 --pick N 选择
python scripts/new_note.py --json data/x.json         # 从结构化 JSON 生成完整笔记（字段见 --example）
python scripts/new_note.py --json data/x.json --section benchmarks/evaluations   # 上游未收录的论文
```

笔记 frontmatter：

```yaml
---
id: scgpt                 # = 目录名，全站唯一
title: scGPT
status: done              # draft（撰写中）| done（已完成）
filled: 2026-05-27
paper: https://www.nature.com/articles/s41592-024-02201-0   # 与上游条目匹配的关键字段
code_url: https://github.com/bowang-lab/scGPT
upstream: false           # 仅当上游未收录该论文时添加
---
```

笔记通过 `paper` 链接与上游条目对应；笔记所在目录必须是该论文在上游的分类。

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
  ├─ 在网站上按上游分类浏览论文，挑选要精读的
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
