# CellWhisperer

> 用 CLIP 式方法把转录组（Geneformer）和 LLM 整理的文本（BioBERT）嵌入同一空间，训练数据是约 108 万个 GEO 样本和 CELLxGENE 伪 bulk；再接一个 LLaVA 式的 Mistral 7B 对话模型，让用户在 CELLxGENE Explorer 里用自然语言搜索、注释细胞并与之对话。

| 速览 | |
|---|---|
| 架构 | 两个模型。嵌入模型：冻结的 Geneformer（转录组）+ 微调的 BioBERT（文本），各接一个 MLP adapter 投到共享的 2,048 维空间（CLIP / LiT）。对话模型：Mistral 7B，配一个两层 adapter 把一个转录组嵌入映射为 8 个 LLM token 嵌入（LLaVA） |
| 输入 | bulk RNA-seq 或（伪 bulk / 单细胞）scRNA-seq 表达谱，取按表达排序的前 2,048 个基因；自由文本查询或提问 |
| 训练目标 | 转录组与文本注释之间的 InfoNCE 对比损失；随后在以转录组为依据的对话上做自回归答案生成 |
| 参数量 | 对话模型基于 Mistral 7B 加两层适配器；嵌入模型基于冻结的 Geneformer + 微调的 BioBERT；适配器参数量论文未报告 |
| 训练数据 | 1,082,413 个转录组-文本对（705,430 个 GEO / ARCHS4 样本 + 来自 257 项研究的 376,983 个 CELLxGENE Census 伪 bulk）；106,610 段训练对话；文本整理约 5,000 A100 GPU 小时，嵌入模型训练在一张 A100 上不到 24 小时，对话微调在四张 A100 上 3 小时 |

## 1. 问题与动机

解读 scRNA-seq 数据既需要生信技能也需要领域知识：聚类、注释、差异表达、基因集分析，各有各的工具和语法。单细胞基础模型号称具备通用能力，但仍然要靠写代码驱动。作者想做一个用普通英语探索单细胞数据的原型：按描述搜索细胞、自动生成聚类标签、针对选中的细胞追问，而且回答要以真实的表达数据为依据。

## 2. 核心思路

借用视觉-语言模型的两套做法。其一是 CLIP 模型，把转录组和它的描述放进同一空间；任意文本查询都能给每个细胞打分（"CellWhisperer score"），由此直接得到零样本注释与搜索。其二是 LLaVA 式对话模型，把转录组嵌入作为少量软 token 输入，让通用 LLM 在"看到"表达状态的情况下谈论这个细胞。

另一个关键在训练数据。作者没有只用 CELLxGENE 的结构化元数据列，而是挖掘 GEO（2 万多项研究，经 ARCHS4 统一重处理），用 LLM（Mixtral 8x7B）把每个样本杂乱的元数据、实验设计和摘要压缩成简洁的生物学描述。单细胞数据按元数据分组做成伪 bulk，这样 bulk 和单细胞数据共用一个训练集。

## 3. 方法

### 3.1 整体流程

```text
GEO 样本（ARCHS4）+ CELLxGENE 伪 bulk ─ 元数据 + 摘要 ─ Mixtral 8x7B ─► 简洁的文本注释
转录组 ─ 排序前 2,048 个基因 ─► Geneformer（冻结）─ MLP adapter ─┐
文本注释 ─ ≤128 个 WordPiece token ─► BioBERT（微调）─ MLP adapter ─┴─► 2,048 维联合空间（InfoNCE）
  ├─ 查询文本 · 细胞嵌入 = CellWhisperer score ─► 搜索、零样本标签、聚类注释
  └─ 细胞（或聚类平均）嵌入 ─ 两层 adapter ─► 8 个软 token ─► Mistral 7B ─► 对话回答
CELLxGENE Explorer：对话框把 "show me ..." 路由到搜索，其余关于选中细胞的问题路由到对话
```

### 3.2 训练数据整理

GEO：722,425 个 ARCHS4 人类转录组，过滤后剩 705,430 个（去掉基因数过少的样本以及与评估集重叠的样本），元数据通过 Entrez 获取。CELLxGENE Census：257 项研究的 1,970 万个细胞，按细胞级元数据分组得到 376,983 个伪 bulk。量化版 Mixtral 8x7B 配合精心设计的 prompt（角色扮演、先推理后作答、少样本示例）为每个样本总结元数据。评估用的 "Human Diseases" 集换了一套处理流程和另一个 LLM（GPT-4），以模拟真实场景中的分布偏移。

### 3.3 嵌入模型

按 LiT 的做法，Geneformer 保持冻结（输出被缓存），只训练 BioBERT 和两个 adapter。batch size 512，训练 16 个 epoch：前 3% 的步数只训练 adapter，之后解冻 BioBERT，再做一次 warm-up 并用余弦衰减。超参数依据去重后 Human Diseases 集上的文本检索来选。用 scGPT、UCE、BioGPT 替换对应模块结果相近。零样本分类时，每个标签写成一句话（"A sample of <cell type> from a healthy individual"），点积在标签间做 softmax，再对各标签的 AUROC 取平均。

### 3.4 对话模型

训练对话（106,610 段）来自按密度平衡的子样本：10,000 段 "simple"（固定问题，以文本注释作答）、10,000 段 "detailed" 和 5,000 段 "complex"（GPT-4 生成），以及 81,610 段多轮 "conversational"（Mixtral 生成）；生成时都以数据集内归一化后的前 50 个基因、前 50 个 GSVA 基因集和文本注释为依据。第一阶段冻结 LLM，只用 108 万条 simple 问答训练 adapter；第二阶段在对话数据上同时微调 Mistral 和 adapter。网页工具里还会把前 50 个基因加进 prompt，效果略有提升。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 转录组-文本检索 | 留出验证集 | 平均 AUROC 0.927 |
| 零样本细胞类型 | Tabula Sapiens，20 种常见类型 / 全部 177 种 | AUROC 0.94 / 0.91（177 种时准确率较低）；错误主要在相近类型之间（monocytes 与 classical monocytes、T 细胞亚群） |
| 零样本细胞类型 | ImmGen bulk、Asian Immune Diversity Atlas、胰腺 meta 分析 | AUROC 分别高于 0.99、高于 0.99、0.89；优于基于 marker 的 CellAssign，与为细胞类型预测微调过的 Geneformer、scGPT、UCE 相当 |
| 零样本疾病 / 组织 | Human Diseases（14,112 个 GEO 样本，229 种疾病亚型）；Tabula Sapiens / Human Diseases 的组织 | 疾病 AUROC 0.82；组织 AUROC 0.75 / 0.87 |
| 数据整合 | Tabula Sapiens 上的 scIB 式基准 | 多模态训练提升了 Geneformer 和 scGPT 嵌入，对 UCE 无益；基于 Geneformer 的 CellWhisperer 总体最好 |
| 基因集概念 | 以 8,812 个基因集名称为查询，与 GSVA 富集比较 | 明显正相关，而训练中从未见过基因集 |
| 器官 marker 发现 | 95,092 个胚胎细胞（受精后 3 到 38 天），查询为器官名 | 与胎儿图谱 marker 重叠（中位 odds ratio 3.3）；每个器官至少 10 个新 marker，有 PubMed 共现支持 |
| 对话是否依据转录组 | 200 条留出问答；匹配嵌入与 30 个不匹配嵌入下的困惑度 | 90% 的情况下更偏好匹配的转录组；困惑度低于提供前 50 基因列表的 Mistral 7B 和 Llama 3.3 70B |

最有用的结论是：仅凭文本查询的零样本注释，在多个数据集上达到了微调后单细胞基础模型的水平；而带 LLM 撰写注释的 GEO bulk 数据，是一个可行的大规模转录组-文本配对来源。对话部分的评估较弱：依靠的是在留出的生成对话上计算困惑度，而不是专家评分；结肠案例只是定性展示。与微调基础模型的比较需要用 LLM 在标签词表之间做映射，这可能对某些模型有利或不利。

## 5. 相关工作

- **[LangCell](langcell.md)**：最接近的单细胞 CLIP 类工作（Geneformer + PubMedBERT，对比与匹配损失，CELLxGENE 细胞配本体文本）；CellWhisperer 的不同在于使用 GEO bulk 数据和 LLM 整理的描述、以伪 bulk 训练，并额外接了对话模型。
- **[Cell2Sentence](cell2sentence.md)** / **[C2S-Scale](c2s-scale.md)**：把基因名文本直接喂给 LLM 的另一条路线；作者指出这需要对每个细胞跑一次昂贵的 LLM，而 CellWhisperer 用廉价的嵌入模型就能给数百万细胞打分。
- **[InstructCell](instructcell.md)** 和 **[scMMGPT](scmmgpt.md)**：同样把细胞编码器与语言模型相连，用于指令跟随和生成；CellWhisperer 的对话模型只"读"细胞（软 token），不生成表达谱。
- **[CLIP](https://arxiv.org/abs/2103.00020) / [LiT](https://doi.org/10.1109/CVPR52688.2022.01759) / [LLaVA](https://arxiv.org/abs/2304.08485)**：嵌入与对话两部分几乎直接复用的视觉-语言方案。

## 6. 局限与思考

- 对话模型会产生幻觉，最常见的是给出过于具体的供体信息（如年龄、性别），这反映了训练文本中此类细节很多；网页工具用隐藏 prompt 来抑制。
- 训练文本本身由 LLM 根据元数据生成，整理用 LLM 的错误会传递下去；公共数据库中覆盖不足的生物学也很难被学好（作者自述）。
- 单细胞信息在训练中只以伪 bulk 平均的形式出现；除常见细胞类型外，对细粒度单细胞状态的区分能力并不清楚（Tabula Sapiens 177 类时准确率下降）。
- CLIP 式打分对查询措辞敏感；在一个数据集上不同改写的一致性不错，但作者也提醒需注意。
- 正文没有对对话回答正确性做专家评分，只有基于困惑度的偏好测试和案例展示。
