# Cell-GraphCompass

> 把每个细胞建成由其基因组成的图：节点特征为基因 ID、分箱表达值和 BioBERT 文本 embedding，边来自先验知识（TF–靶基因、共表达、染色体位置）。在 5000 万人类细胞上用掩码表达预测预训练 GNN + Transformer。

| 速览 | |
|---|---|
| 架构 | 节点与边特征 encoder → 3 层消息传递 GNN → 12 层 Transformer（8 头，隐藏维度 512）→ 各任务 decoder；另设一个与所有基因节点相连的全局细胞节点 |
| 输入 | 每个细胞一张图，最多 1,200 个基因，从 10,000 个高变基因中采样；节点 = 基因 ID + 分箱 log 表达 + NCBI 基因描述的 BioBERT embedding；边 = TF–TG、共表达（r > 0.6）、染色体位置 |
| 训练目标 | 遮住 40% 的表达值，用剩下的 60% 和细胞节点去预测 |
| 参数量 | 论文未报告 |
| 训练数据 | 5000 万人类细胞（scCompass-h50M）；另有一个小鼠版本，先在 2000 万单细胞上预训练、再在 30 万 bulk 样本上继续预训练，用于敲除预测 |

## 1. 问题与动机

从 [scBERT](scbert.md) 到 [scGPT](scgpt.md)、[scFoundation](scfoundation.md)、[GeneCompass](genecompass.md)，单细胞基础模型都是 Transformer，把细胞当作由基因组成的 "句子"。但细胞内的基因并没有天然顺序，而且这些模型只从表达谱学习，忽略了大量已整理好的基因功能和基因间关系知识。作者认为图才是更自然的细胞表示，而加入先验知识既能提升性能，也能降低对数据质量的依赖。

## 2. 核心思路

把细胞表示为一张图：节点是细胞中的基因，边来自外部知识；再让局部的消息传递（GNN）和全局的注意力（Transformer）配合工作。

- **六类特征。** 三类节点特征：基因词表 ID、分箱表达值、基因 NCBI 文本描述的 BioBERT embedding。三类边：TF 对靶基因的调控、相关系数阈值 0.6 以上的共表达、染色体位置关系。知识库覆盖 44,858 个基因、约 125 万对 TF–TG 和约 217 万对位置关系。
- **先 GNN 后 Transformer。** GNN 沿知识边传播信息、提取局部上下文，Transformer 补上稀疏图缺少的长程相互作用。
- **全局细胞节点**与所有基因节点相连，显式承载细胞状态，并作为细胞 embedding。

这是同一大团队在 GeneCompass 之后的又一步 "知识引导"：GeneCompass 把先验加进 Transformer 的 token embedding，Cell-GraphCompass 则把先验变成图的拓扑。

## 3. 方法

### 3.1 整体流程

```text
细胞计数 ─► 归一化（10k）+ log1p ─► 10,000 个 HVG ─► 采样 1,200 个表达基因 ─► 数值分箱
                                                                  │
  知识库 ─► 节点特征：基因 ID │ 分箱表达 │ BioBERT(NCBI 描述)
        └─► 边特征：TF–TG │ 共表达（r>0.6）│ 染色体位置
                                                                  │
                         encoder ─► 3 层 GNN（带边特征的消息传递）
                                                                  │  + 全局细胞节点
                                      12 层 Transformer（8 头，d=512）
                                                                  │
               decoder：掩码表达 │ 细胞 embedding │ 分类器 │ 扰动 │ 敲除
```

### 3.2 构图

预训练时只有非零表达基因作为节点，按表达量从数据集的 HVG 中采样；下游任务则直接用 HVG 及其完整表达值。数值分箱沿用 scGPT 的做法。公开代码中，GNN 是自定义的消息传递层，消息 MLP 的输入是两端节点 embedding 加上边 embedding；有几个 decoder 与 scGPT 相同（掩码值 decoder 和基于细胞 embedding 的表达 decoder）。

### 3.3 预训练与微调

预训练遮住 40% 的表达值。批次整合任务在目标数据集上继续用同一自监督目标微调；细胞注释加分类器；扰动预测沿用 GEARS 的设置。bulk 敲除预测用小鼠模型做两步迁移：先在 2000 万小鼠单细胞上预训练，再在 30 万小鼠 bulk RNA-seq 样本上继续预训练，最后在 3,300 多个 bulk 敲除实验上微调。它的两步 decoder 先判断 "变或不变"，再判断 "上调或下调"，以应对仅约 4% 的正类。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 基因层面零样本 | 6 个基因分类数据集（剂量敏感性、染色质与网络动态），用词表 embedding 做 5 折交叉验证；对比 gene2vec、BioBERT、随机 embedding | 6 个全部最佳 |
| 基因间相互作用 | 8 个 STRING / ChIP-seq 数据集，用 embedding 余弦相似度，EPR 与 AUPR | 8 个全部最佳 |
| 批次整合 | 嗅周皮层、PBMC 10k、COVID-19（18 批）、人胰腺（9 批）；微调与零样本，对比 Geneformer、scGPT、scFoundation | 两种设置下得分都最高；零样本结果只比微调略低 |
| 细胞类型注释 | MS（健康→患者）、髓系（跨癌种）、胰腺（跨数据集）、肺（144 个亚型） | 结果最好，冻结 embedding 的线性探针优势尤其明显，只有 CGCompass 达到令人满意的准确率；MS 中多数类型逐类准确率超过 90% |
| 单细胞扰动 | Norman（未见过的扰动条件）、Adamson、Dixit；对比 GEARS、scGPT | MSE 与相关性指标均优于两者，小样本的 Dixit 上优势很大 |
| 控制变量比较 | Geneformer、scGPT、CGCompass 都在同一 500 万细胞子集上重新预训练 | 微调后在整合、注释、扰动三项任务上 CGCompass 都最好 |
| bulk 敲除方向 | 小鼠，三分类与五分类 | 普通 Transformer 把所有基因都预测为 "不变"（准确率 95%，DE 基因几乎为零）；CGCompass 找出的 DE 基因最多，其上调/下调预测约一半正确 |

同数据下的控制变量比较，以及各项消融（去掉图、去掉预训练、逐个去掉知识特征），是最有信息量的部分，因为它们把架构和语料的作用分开了。不过几乎所有数字都在补充表格里，正文主要报告排名，很难从正文判断效果大小。部分基线（零样本模式下的 Geneformer、scGPT）在这类设置下已知较弱；扰动评测也没有纳入作者自己在讨论中提到的简单线性基线。

## 5. 相关工作

- **[GeneCompass](genecompass.md)**：同一研究生态、同一预训练语料系列（scCompass）。GeneCompass 把先验知识作为 token 级 embedding 加进 Transformer，Cell-GraphCompass 则把知识变成图，在 Transformer 前加了 GNN。
- **[scGPT](scgpt.md)**：直接基线。本模型基本沿用了它的数值分箱、掩码表达预训练和 decoder 设计，主要改动是加入图结构前端。
- **[GEARS](https://www.nature.com/articles/s41587-023-01905-6)**：同样用 GNN 做扰动预测，但它用共表达和 GO 构建所有细胞共享的基因图；Cell-GraphCompass 为每个细胞单独构图，节点随表达而变，并且经过预训练。
- **[UCE](uce.md)** / **[TranscriptFormer](transcriptformer.md)**：在先验知识上走相反的路线，只通过基因的蛋白序列 embedding 引入先验，不使用人工整理的相互作用图。

## 6. 局限与思考

- 只用转录组。作者把多组学，以及比 BioBERT 更强的文本模型（GenePT 一类）列为未来工作。
- 正文几乎不报告指标的绝对值。具体数字、GNN 公式和超参数都放在补充方法与表格里，我读到的文本中没有这些内容。
- 人工整理的图有其自身偏差：TF–TG 数据库偏向研究充分的基因，共表达阈值固定为 0.6。除了逐特征消融，模型对图质量有多敏感并不清楚。
- 每个细胞只保留从 HVG 中采样的 1,200 个基因，HVG 之外的低表达基因永远不会进入图。
- 正文没有给出总参数量和算力预算。
