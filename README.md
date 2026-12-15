# VirtualCell — 单细胞基础模型演化树笔记

[OmicsML/awesome-foundation-model-single-cell-papers](https://github.com/OmicsML/awesome-foundation-model-single-cell-papers) 的配套中文学习笔记。

网站把上游的演化树（`figs/evo_tree.png`）重建成可交互的 SVG。树上 85 个模型各有一篇笔记，点击节点就能打开。树之外的论文不写笔记，需要时直接查上游清单。进度见 [PLAN.md](PLAN.md)。

## 结构

```
awesome-foundation-model-single-cell-papers/   上游（git submodule）：论文清单 + 演化树原图
scripts/evo_tree.json                          演化树的结构化重建（节点坐标、模态、主干、时间轴）
scripts/vc.py                                  唯一的维护脚本：sync / new / todo
notes/<id>.md                                  英文笔记（源语言），frontmatter 的 node 指向树上的节点
notes/<id>.zh.md                               对应的中文版，章节与英文版一一对应
notes/_template.md, _template.zh.md            中英文模板
PLAN.md                                        进度表（自动生成）
docs-viewer/                                   网站（React + Vite），push 到 main 后自动部署到 GitHub Pages
```

树的三条主干和十种模态分别对应上游 *Single-Cell Foundation Models* 下的子分类，对应关系写在 `evo_tree.json` 的 `modalities[].upstream` 里。`vc.py sync` 会校验每个节点在上游的分类与它在树上的颜色一致。

## 写笔记

```bash
python scripts/vc.py todo            # 列出待写节点
python scripts/vc.py fetch GenePT    # 下载论文全文与代码到 cache/（--all 处理全部节点）
python scripts/vc.py new GenePT      # 基于模板创建 notes/genept.md 与 genept.zh.md（draft）
# 写完后把 frontmatter 的 status 改为 done，并补上 filled 日期
python scripts/vc.py sync            # 校验 + 更新 PLAN.md
```

这些论文都以英文发表，因此笔记以英文为源语言，中英文一次写成。网站默认显示英文，右上角按钮切换到中文（也可以在链接后加 `?lang=zh`）。

模板有 6 个一级章节：问题与动机、核心思路、方法、实验与结论、相关工作、局限与思考。几点约定：

- 论文、期刊、年份和代码链接由网站自动显示，正文不重复。
- 以论文为主要信息来源，代码只在帮助理解方法时再读，不写文件路径和行号。
- 速览表固定五行：架构、输入、训练目标、参数量、训练数据。论文没给的写"not reported"（中文写"论文未报告"），有多个版本的逐个列出，不训练的模型写"no training"。
- "方法"用 2 到 5 个子节，按模型挑选（输入表示、架构、预训练、微调或强化学习、推理用法等），没有内容的小节直接删掉。
- "实验与结论"的表格每行是一个评测任务或案例，列出对比对象；结果只在图里的写定性描述并注明"(figure only)"。
- "相关工作"只写有明显继承或对照关系的几篇，每个加粗的名字都要有链接：树上的模型链接到笔记，其他工作链接到论文（优先 DOI，其次 arXiv）。几个工作写在一条里时用 " / " 分隔。对照表 `scripts/refs.json` 里没有的工作，补一行后运行 `python scripts/vc.py link`。
- 中文版没有 frontmatter，一级章节的数量和顺序与英文版一致；专有名词保留英文。
- 标成 `done` 的笔记必须有中文版，两个版本都不能有空章节、模板占位文字或没加链接的相关工作，速览表必须是上面的五行，`vc.py sync` 会检查。
- 写作说明以注释形式写在模板里，`vc.py new` 创建笔记时会去掉。

写之前先运行 `fetch` 准备材料，所有内容都放在 `cache/` 下，不入库：
- 论文全文存为 `cache/papers/<id>.txt`，来源可以是 arXiv、开放获取页面、Europe PMC，或你手动放进去的 PDF。
- 代码浅克隆到 `cache/repos/<id>/`。

bioRxiv、OpenReview 和付费墙后的论文无法自动下载，会列进 `cache/MANUAL.md`。在浏览器中下载 PDF，存为 `cache/papers/<id>.pdf`，再运行一次 `fetch`。PDF 打不开时，可以把全文网页另存为 `<id>.html`，或把全文粘贴进 `<id>.txt`。全部到齐后清单会自动删除。论文里找到的代码仓库地址会自动写回 `evo_tree.json` 的 `code` 字段，网站据此显示代码链接。

笔记 frontmatter：

```yaml
---
node: scGPT          # 演化树节点名（必须与 evo_tree.json 中的 name 一致）
status: done         # draft | done
filled: 2026-05-27
---
```

笔记之间的链接写成 `[scGPT](scgpt.md)`，网站会把它解析为站内跳转。

## 同步上游

```bash
git submodule update --init                                                 # 首次克隆后
git submodule update --remote awesome-foundation-model-single-cell-papers   # 拉取上游最新
python scripts/vc.py sync
```

如果上游改了演化树原图，`sync` 会提示。对照新图更新 `scripts/evo_tree.json` 后，运行 `python scripts/vc.py sync --accept-tree` 记录新图的哈希。

## 本地开发

```bash
cd docs-viewer
npm install
npm run dev       # 启动前自动运行 vc.py sync 生成 src/generated/catalog.json
npm run build
```

`docs-viewer/public/notes` 是指向 `notes/` 的符号链接。CI（`.github/workflows/pages.yml`）在 PR 上只构建，在 main 上构建并部署。
