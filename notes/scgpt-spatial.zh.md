# scGPT-spatial

> 在 30M 空间细胞/spot 上对 scGPT 做继续预训练，加入按测序协议路由的混合专家解码器，以及"用空间邻居的嵌入重建本细胞表达"的目标，使一个模型同时处理 Visium、Visium HD、MERFISH 和 Xenium。

| 速览 | |
|---|---|
| 架构 | scGPT Transformer（12 层，8 头，d = 512），由 scGPT-human 初始化；外加 modality 嵌入和 4 专家、top-2 的 MoE MLP 解码器 |
| 输入 | scGPT token：基因 ID + 分箱表达，最多 600 个上下文基因，加 CLS token；一个细胞及其空间近邻组成的 patch 作为一个 mini-batch |
| 训练目标 | 生成式基因表达预测（MSE），分三个层次：逐基因（GEP）、由自身 CLS 嵌入（intra-spot）、由 k 个最近邻 CLS 嵌入的平均（inter-spot） |
| 参数量 | 论文未报告 |
| 训练数据 | SpatialHuman30M：约 30M 人类细胞/spot，821 张切片，20 多种组织；Xenium 48%、MERFISH 40%、Visium + Visium HD 12%；75% 为癌症样本；4 张 A100 训练 4 个 epoch |

## 1. 问题与动机

在 scRNA-seq 上预训练的基础模型把每个细胞孤立看待，也从未见过空间技术的数据分布。各种空间技术之间差别很大：Visium 在多细胞 spot 上测全转录组，MERFISH 和 Xenium 在单细胞分辨率上只测几百个预选基因。作者希望用一个模型协调这些协议，捕捉哪些细胞状态在空间上共定位，同时继承 scGPT 在解离数据上学到的知识。

## 2. 核心思路

不从零开始：用 [scGPT](scgpt.md) 初始化，保留它的 tokenization、带掩码注意力的生成式目标和词表，再在空间数据上继续训练，并做两处改动。

1. **协议感知的解码。** 可学习的 modality 嵌入拼接在 Transformer 的输出端（而不是输入端），表达值由一个 4 专家、top-2 门控的 MoE 头解码。设想是协议间的技术差异由 modality 嵌入和专家吸收，共享的 Transformer 则输出与协议无关的细胞嵌入。
2. **不用坐标的邻域监督。** 坐标从不输入模型，只用于组 batch：每个 batch 是一个细胞加上它的 n − 1 个最近邻构成的"patch"。在 patch 内，一个细胞的 query 基因既要能从它自己的 CLS 嵌入预测，也要能从其 k 个最近邻 CLS 嵌入的平均值预测。这迫使嵌入携带"周围是什么"的信息，同时模型仍可用于任何坐标系的切片。

## 3. 方法

### 3.1 整体流程

```text
切片 ──> 按坐标建 kNN 图 ──> patch = 细胞 + (n-1) 个最近邻（一个 mini-batch）
每个细胞：[CLS] + 上下文基因（id + 分箱值，仅非零）+ query 基因（仅 id，零/非零 1:1）
   │
   ▼
scGPT Transformer（掩码注意力：query 基因只看上下文，彼此不可见）
   │                                   │
   ├─ query 基因嵌入 h_j               └─ CLS spot 嵌入 h_s
   │   ⊕ modality 嵌入                     ⊕ modality 嵌入
   ▼                                    ▼
 MoE 解码器（4 专家，top-2）──> GEP 损失   h_s · q_j ──> intra-spot 损失
                                          mean(k 近邻的 h_s) · q_j ──> inter-spot 损失
```

### 3.2 数据与归一化

SpatialHuman30M 主要来自 10x Genomics 与 Vizgen 公开数据、CELLxGENE 和 GEO，只保留 scGPT-human 词表中的基因。为了让不同协议可比，采用两级均值归一化：先用每张切片所有非零值的均值归一化，再把每个基因的非零值除以其语料级非零均值（顺带压低管家基因的权重）。之后按 scGPT 的方式在细胞内分箱。

### 3.3 训练目标

三个损失都是 query 基因表达的均方误差，等权相加；待预测基因比例从 0.25、0.5、0.75 中采样。GEP 通过 MoE 头从每个 query 基因自身的输出解码；intra-spot（即 scGPT 的 GEPC）从细胞的 CLS 嵌入解码；inter-spot 从邻域平均 CLS 嵌入解码，梯度因此会流入邻居细胞的表示。没有坐标的切片随机组 batch。

### 3.4 下游用法

- **整合与聚类**：零样本 CLS 嵌入 + Louvain；单切片空间域聚类则用相同的空间目标加 scGPT 的 elastic cell similarity 损失微调。
- **去卷积与插补**：把 spot 和参考细胞的嵌入拼接到表达矩阵上，放进 Tangram 的映射优化；插补时先用嵌入空间的 K-means 中心概括参考集。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 多模态整合（零样本） | 胎肺，Visium + Xenium，取共有基因 | AvgBIO 0.86，对比 PCA 0.68、Seurat v4 0.25；PCA 按模态拆开基质细胞，Seurat 把基质与上皮混在一起 |
| 多切片整合（零样本） | 5 张方向不同的 MERFISH 胎儿丘脑切片 | AvgBIO 比基线高 10–15%，批次混合与 Seurat v4 相当 |
| 空间域聚类（微调） | Visium 人 DLPFC，12 张切片 | ARI 比 SpaGCN、stLearn 最多高 8–10%，且只用转录组 |
| 去卷积 | 10 张 Visium 乳腺切片，scRNA/snRNA 图谱为参考，判断主导细胞类型 | 平均 macro F1 0.58，比 Tangram 高 6%；Cell2location 被描述为过度平滑 |
| 插补 | MERFISH 丘脑 + scRNA-seq 参考（6 个基因）；Xenium 胎肺 + Visium 参考（5 个基因） | MERFISH 上中位 Pearson 超过 0.6；两个场景都高于 Tangram |

最有意思的是 inter-spot 目标：仅靠 batch 构造和损失设计，就把空间语境注入单细胞级 Transformer。不过结果只能算初步证据：每个任务只用一个数据集，基线很少（整合只比 PCA 和 Seurat，插补只比 Tangram），插补只测了 5–6 个基因，去卷积和插补流程本质上是"Tangram + 额外嵌入特征"而非新方法。论文没有消融实验区分继续预训练、MoE 解码器和 inter-spot 损失各自的贡献，也没有和未经空间预训练的 scGPT-human 比较。

## 5. 相关工作

- **[scGPT](scgpt.md)**：母模型；scGPT-spatial 复用其架构、权重、词表、分箱及 GEP/GEPC 目标，新增 MoE 解码器、modality 嵌入和 inter-spot 目标。
- **[Nicheformer](nicheformer.md)**：同样在空间数据上训练且不编码坐标，也加入了技术 token，但用排序 token + MLM，预训练中完全不利用邻域；scGPT-spatial 则把邻居用作训练信号。
- **[Novae](novae.md)**：用图网络显式建模邻域，输出 niche 级表示；scGPT-spatial 保留单细胞 Transformer，只让邻居通过损失函数参与。
- **[Tangram](https://doi.org/10.1038/s41592-021-01264-7)**：scGPT-spatial 在去卷积与插补中嵌入其中的映射框架。

## 6. 局限与思考

- 没有消融：从 scGPT 初始化、MoE 解码器、inter-spot 损失、归一化各贡献多少不清楚，MoE 专家是否真的按协议分工也没有验证。
- 正文没有报告 patch 大小 n 和邻域大小 k。
- spot 级（Visium）与细胞级（Xenium、MERFISH）数据共用一个 CLS 嵌入空间；对多细胞 spot 和单细胞而言"邻域平均"的含义有何不同，论文没有讨论。
- 评估面窄（每个任务一个数据集、基线少、插补基因数少），很多结果以相对基线的百分比给出，而非绝对数值。
- 作者提出的后续方向：加入组织学图像、应对成像技术更高的稀疏度、扩展到蛋白组等其他模态。
