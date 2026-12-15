# SCARF

> SCARF 是配对 RNA + ATAC 的基础模型：两个模态各有一个编码器（基于改造的 Mamba 主干），在 270 万个 10x Multiome 细胞上做掩码重建预训练，并以 CLIP 的方式对齐两者的 [CLS] 嵌入。同一个模型因此可以给出联合细胞嵌入，做跨模态匹配和（基于检索的）模态翻译。

| 速览 | |
|---|---|
| 架构 | RNA、ATAC 两个独立编码器，基于改造的 Mamba 主干；[CLS] 经投影进入共享空间 |
| 输入 | RNA：19,365 个蛋白编码基因，归一化后除以全语料基因中位数，按排名 token 化（仿 GeneCompass），加 [CLS]；ATAC：1,743,872 个 peak 的参考集合上的 peak，二值化后 TF-IDF 加权 |
| 训练目标 | 各模态内的掩码 token 重建 + 模态间对比损失（CLIP 式，带负样本队列）+ 基于截断的正则，加权求和 |
| 参数量 | 论文未报告（正文未给出） |
| 训练数据 | X-Omics：来自 GEO 中 454 个公开 10x Multiome 数据集的 270 万个细胞，21 种人类组织，全部从原始 reads 重新处理 |

## 1. 问题与动机

scRNA-seq + scATAC-seq 的整合工具（scGLUE、uniPort、Seurat、Harmony 等）都要逐数据集训练，常依赖基于图的对齐，学不到可以跨数据集迁移的先验。RNA 有基础模型（scGPT、Geneformer、scFoundation、GeneCompass），DNA 也有（DNABERT），但据作者所说，还没有专门为配对 RNA 和 ATAC 联合分析构建的基础模型。SCARF 想借助一个大规模、统一处理的 multiome 语料填补这一空白。

## 2. 核心思路

- **大规模、统一重处理的 multiome 语料。** 454 个数据集全部从 SRA/BAM 出发，经 Cell Ranger ARC、统一质控和同一套参考 peak（先用 ArchR 逐样本 call peak，再定量到 174 万 peak 的并集上），跨数据集的特征因此一致。
- **模态特异学习 + 共享空间。** 各编码器内部的掩码重建学习模态特有的结构，配对细胞之间的 CLIP 式对比对齐学习两者共有的部分。两个 [CLS] 嵌入拼接后就是联合细胞表示，每个模态的嵌入也可以代替另一个模态使用。
- **Mamba 主干**，以线性代价处理很长的基因和 peak 序列。

## 3. 方法

### 3.1 整体流程

```text
10x Multiome 原始数据（454 个数据集）──Cell Ranger ARC + 质控──>
   RNA：蛋白编码基因 → 归一化、log1p、除以语料中位数 → 排序后的基因 token + [CLS]
   ATAC：fragments → 参考 174 万 peak → 二值化 → TF-IDF → peak token + [CLS]
        │                                   │
   RNA 编码器（基于 Mamba）            ATAC 编码器（基于 Mamba）
        │ 掩码重建                         │ 掩码重建
        ▼                                   ▼
   [CLS]_RNA ──投影──┐               ┌──投影── [CLS]_ATAC
                     └─ CLIP 对比损失（负样本队列）─┘
        │
下游：拼接嵌入（联合表示）
      跨模态匹配（嵌入 + Sinkhorn 最优传输）
      ATAC→RNA 翻译（在参考集中做 KNN 查找）
      小样本注释（嵌入上的逻辑回归）
```

### 3.2 训练

- 损失：RNA 重建、ATAC 重建、对比对齐和正则（描述为基于截断的惩罚，用于限制离群值影响）的加权和。
- AdamW（权重衰减 0.001），cosine 学习率，1,000 步预热，峰值学习率 5e-4，batch size 32，8 张 GPU 混合精度训练 4 个 epoch；用 RNA/ATAC 嵌入的动态队列为对比学习提供更多负样本。

### 3.3 下游流程

- **匹配**：非配对细胞的 RNA 与 ATAC 嵌入先用 Sinkhorn 最优传输进一步对齐，再配对。
- **翻译**：零样本、基于检索。对每个 query 细胞，在一个模态的嵌入空间里找 10 个最近的参考细胞（余弦距离），按 softmax 权重平均它们在另一模态的谱。
- **注释**：在 SCARF 嵌入上训练逻辑回归，用 10% 的细胞训练、其余 90% 测试。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 零样本细胞表示 | hBrain、hPBMC（10x）和一个 BMMC 数据集；对比 scGPT、scFoundation（RNA）与 scBasset（ATAC） | 拼接后的 RNA+ATAC 嵌入在三个数据集上的 NMI、ARI、AMI、ASW、homogeneity 和 AvgBio 都最好（以图展示） |
| 跨模态匹配 | 10x PBMC multiome，12,073 个细胞、15 种类型；对比 scGLUE、Seurat、Harmony、LIGER、uniPort、scVI | 匹配概率最高、FOSCTTM 最低；细胞类型匹配准确率 0.854，仅次于 Harmony；15 种类型中 9 种超过 0.8 |
| ATAC → RNA 翻译 | PBMC，从参考集检索 | 预测的 RNA 嵌入保留了细胞类型结构；示例基因（FCGR3A、CD247 等）预测与实测表达的 Pearson r = 0.70–0.87 |
| 小样本注释 | 10% 参考 / 90% query | 准确率、macro F1、召回、精确率都在 0.75 以上，优于 scFoundation |

值得记住的是语料和双塔设计：270 万个 multiome 细胞统一重处理，再加上 CLIP 式对齐，得到的嵌入可以用任一模态查询另一模态。需要注意：大部分结果只有图，正文数字很少；拿单模态基线与同时使用两个模态的拼接嵌入比较，并不对等；所谓"翻译"是从配对参考集中做最近邻检索，不是生成，参考集里没有的谱就产生不出来；基因层面的相关性只展示了挑选出的 marker 基因；匹配和翻译都只在一个 PBMC 数据集上测试。

## 5. 相关工作

- **[GeneCompass](genecompass.md)**：SCARF 采用了它基于排名的 RNA token 化（用全语料基因中位数归一化）。
- **[scGPT](scgpt.md)、[scFoundation](scfoundation.md)**：作为基线的纯 RNA 基础模型。SCARF 的主张是，在联合预训练的模型中加入 ATAC 能改善细胞表示。
- **[EpiAgent](epiagent.md)**：SCARF 的 ATAC 输入（固定参考上二值化、TF-IDF 加权的 peak）与 EpiAgent 构造细胞句子时的预处理相近，但 SCARF 把 ATAC 与配对 RNA 一起预训练。
- **[EpiFoundation](epifoundation.md)**：同样使用配对 multiome 数据，但只把 RNA 当作监督信号（ATAC → 二值基因表达）；SCARF 对两个模态都做编码，并对称地对齐。
- **[CLM-X](clm-x.md)**：同期面向配对 multiome 场景的 RNA + ATAC 基础模型。
- **[scGLUE](https://doi.org/10.1038/s41587-022-01284-4) / [uniPort](https://doi.org/10.1038/s41467-022-35094-8)**：逐数据集的整合方法，SCARF 想用预训练、可迁移的模型取代它们。

## 6. 局限与思考

- 论文正文没有详细说明 ATAC peak 怎样变成编码器的 token（每个细胞多少 peak、如何排序、值如何嵌入），也没有给出模型规模和掩码比例。代码看起来是 peak ID token 配 IDF 值，但我没有深入核实。
- 正文称 Mamba 具有"self-attention 和门控"机制，又说 RNA 编码器使用 self-attention。两个编码器中注意力和 Mamba 各占多少，并不清楚。
- 摘要说覆盖"多种组织和物种"，但方法部分描述的语料只有人类数据。
- 零样本翻译依赖一个覆盖 query 细胞类型的配对参考集。
- 评估的数据集少，以 PBMC 为主；讨论部分提到扰动和调控元件方面的应用，但文中没有相应分析。
