# 项目记忆

本文档记录 VirtualCell 开发中做过的决策、踩过的坑和待办事项，供维护者和以后的 AI 协作会话快速接手。目录结构、笔记写法、`vc.py` 用法和本地开发流程见 [README.md](README.md)，这里不再重复；待写和待补的条目见自动生成的 [PLAN.md](PLAN.md)。

最后更新：2026-12-29

## 定位决策

- **本项目是上游的配套笔记。** VirtualCell 是 [OmicsML/awesome-foundation-model-single-cell-papers](https://github.com/OmicsML/awesome-foundation-model-single-cell-papers) 的配套双语学习笔记。上游以 git submodule 引入，论文列表和分类都以上游为准，本项目不另建目录。
- **只写进化树上的模型。** 主线是上游 `figs/evo_tree.png` 的交互式重建，只为树上的 85 个模型写笔记。原因是上游论文太多，全部覆盖做不完也读不完。所以树外的笔记已全部删除，也不提供全列表浏览。树外的相关工作只在笔记的 Related work 中以链接形式出现，链接映射存放在 `scripts/refs.json`。
- **英文是源语言。** 笔记以英文为源（`notes/<id>.md`），中文译本是 `notes/<id>.zh.md`，两者一次写成。网站默认显示英文，只保留一个语言切换按钮（也可以用 `?lang=zh` 切换）。
- **树不等于谱系。** 这个领域的发展并不遵循树形结构。树只用作导航，笔记模板不要求写"继承自谁"，相关工作写在 Related work 一节。

## 工作流约定

- **直接在 `main` 上开发并推送。** 推送到 `main` 会自动部署 GitHub Pages（https://zf-li23.github.io/VirtualCell/）。推送之前先征求维护者同意。
- **提交信息末尾**加上 AI 协作的 `Co-Authored-By` 行。
- **本机没有安装 `gh` CLI。**
- **改动之后依次检查：** `python3 scripts/vc.py sync --check`，然后在 `docs-viewer/` 下运行 `npm run lint && npm run build`。改动涉及页面时，还要用无头 Chromium 截图核对：先运行 `npx vite preview --port 4317`，用完后执行 `pkill -f "vite previe[w] --port 4317"` 关闭。

## 笔记规范要点

完整模板见 `notes/_template.md`，下面几条由 `vc.py sync` 强制检查：

- 状态为 done 的笔记必须有中文版，且中英文的 `##` 标题数量一致。
- 不允许空章节，也不允许残留模板占位行。
- At a glance 表格必须有 Parameters / Training data 行（中文为 参数量 / 训练数据），不能再出现 Scale / 规模 行。
- Related work 中的每个加粗名称都必须带链接，按以下顺序解析：树上的笔记 → `refs.json` → 上游条目。`vc.py link` 可以自动补链接。
- 旧笔记的 Results 表头仍是 "Task | Setting …"（约 82 篇，即中英文共 164 个文件），这是有意保留，没有迁移。新笔记使用 "Task/case | Compared with | Result"。

## 论文获取经验（`vc.py fetch`）

- **全文是写笔记的前提。** 写笔记之前应先拿到论文全文，代码仓库则做浅克隆，两者都缓存在 `cache/`（不纳入 git）。仓库地址作为元数据写在 `evo_tree.json` 的 `code` 字段，目前 85 个模型中有 74 个带代码链接。
- **自动下载的来源顺序：** arXiv → `citation_pdf_url` → 网页 HTML → Europe PMC → arXiv 标题搜索。
- **这些站点会拦截脚本，需要手动下载：** bioRxiv、OpenReview、Cell、Wiley。下载的 PDF、保存的 HTML 网页或粘贴的纯文本都放进 `cache/papers/<id>.*`，再次运行 fetch 会自动识别；如果手动文件比已有缓存新，fetch 会重新转换。
- **付费墙陷阱：** 网页 HTML 可能只有摘要加付费墙。fetch 现在会检查 PAYWALL 关键词，并要求 References 之前的正文不少于 3000 词；PDF 至少要 1500 词。scBERT、Geneformer、EpiAgent、scTranslator 都曾因此误用摘要写成笔记，后来已用全文重写。
- **注意下载到的是不是论文本身：** scMulan 第一次下载到的是整本 RECOMB 会议论文集，后来改用 bioRxiv v1。
- **从 PDF 抽取 URL 时要核对：** PDF 换行断字可能拼错组织名，STPath 就因此一度链到了错误的组织。scHyena 论文中的仓库地址已经失效，所以没有填写。

## 派发智能体的经验

- **模型选择：** 优先用 Opus 5.5。Fable 5.2 需要账户有用量额度，没有额度时会返回 429。Sonnet 可以作为后备。
- **按谱系或主题分组：** 每个智能体负责一组相关论文，大约 8 个智能体可以覆盖 85 篇。不要派发太多智能体，以免过度思考、浪费额度。
- **给智能体的简报要写清：**
  - 先读模板和全文，一次写完一篇（中英文同时）再开始下一篇。
  - 不要修改 `evo_tree.json`，也不要提交。
  - 写完后运行 `sync --check` 自检。
- **生物安全分类器会拦截部分工作：** Opus 5.5 的 `[bio]` 安全防护会拦截部分扰动预测类论文的撰写，第 2、3、8 组曾被中途停止。被拦截后不要在主会话里替智能体代写，因为防护同样作用于主会话。

## 待审阅事项

- 第 2、3 组和第 8 组的一部分，共约 25 篇，没有经过安全审阅，需要人工通读。
- SToFM、HEIST、scELMo、CellTok、scMMGPT 这几篇的表格内容可能错乱，需要核对。
- 有两处判断需要确认：
  - Geneformer 的参数量写为"未报告"，V2 的笔记写约 10M。
  - Novae 的参数量写为"约 128 MB"。
- 树上还有 11 个模型没有代码链接：RVQ-Alpha、ST-Align、CLM-X、STORM、SCALE、scHyena、Teddy、Atacformer、PULSAR、STACK、Lingshu-Cell。
