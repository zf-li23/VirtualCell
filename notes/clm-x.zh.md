# CLM-X

> CLM-X 是面向 scRNA-seq 和 scATAC-seq 的 BEiT-3 式多路（multiway）Transformer：注意力在模态间共享，前馈层则按 RNA、ATAC、配对输入分设专家。它分阶段做掩码重建预训练（先纯 RNA，再纯 ATAC，最后在配对数据上交叉条件掩码），因此同一个编码器能接受纯 RNA、纯 ATAC 或配对细胞，也能利用大量非配对数据。

| 速览 | |
|---|---|
| 架构 | 多路 Transformer，12 个 pre-norm block、8 头、d = 512；共享多头自注意力，外加按输入类型路由的三个 FFN 专家（R-FFN、A-FFN、RA-FFN）；RNA 分箱和 ATAC peak 各用单层解码器 |
| 输入 | RNA：最多 2,000 个非零基因 token（6 万词表）+ 细胞内保序的表达分箱（B = 50），仿 scGPT；ATAC：115 万 cCRE 参考按基因组顺序切成 1,998 个 patch，每个约 575 个二值化 cCRE（沿用 CLM-Access 的 token 化）；配对细胞两者拼接，最多约 4,000 个 token |
| 训练目标 | 掩码值重建（RNA 分箱用 MSE，ATAC 逐 peak 用 BCE）：单模态阶段掩码 15%；配对阶段掩码 50%，先由 RNA 重建 ATAC，再由 ATAC 重建 RNA |
| 参数量 | 论文未报告 |
| 训练数据 | 3,600 万个 scRNA-seq 细胞（CELLxGENE）、280 万个 scATAC-seq 细胞（CLM-Access 语料）、37 万个配对 RNA–ATAC 细胞（来自 scCLIP） |

## 1. 问题与动机

现有多模态整合方法（MultiVI、Multigrate、MIRA、scJoint、scBridge、scMoMaT）都针对特定任务，依赖各模态各自的过滤（高变基因、高变 peak），训练数据也小。单个模态各有基础模型（RNA 有 scGPT、Geneformer、scFoundation；ATAC 有 GET、EpiAgent、CLM-Access）。少数 RNA–ATAC 联合模型（scCLIP、SCARF）采用对比学习，作者认为这类目标主要是对齐配对样本，难以在模态间传递互补信息，而且绑定于特定的模态对，依赖稀缺的配对数据。作者想要一个灵活的编码器：既能处理单模态输入也能处理配对输入，能利用大规模单模态语料，并以生成的方式学习跨模态依赖。

## 2. 核心思路

- **多路 Transformer（来自 BEiT-3）。** 每个 block 的注意力模块在各模态间共享，token 则按类型路由到 RNA、ATAC 或融合 FFN 专家。共享注意力让 3,600 万 RNA 细胞和 280 万 ATAC 细胞中学到的知识迁移到配对场景，独立的专家保留各模态的特性。
- **统一的 token + value 表示。** 两种模态都表示为最多 2,000 个（身份 token, 值）对：基因配表达分箱，或基因组 patch 配二值 peak 向量。配对细胞拼成一个上下文，跨模态交互就是普通的自注意力。
- **以交叉条件掩码代替对比学习。** 配对阶段先掩码 ATAC、由可见的 RNA 重建，再反过来，模型因此学会双向翻译，这也是它在翻译任务上优势最大的原因。

## 3. 方法

### 3.1 整体流程

```text
RNA 细胞： 基因 token（≤2,000 个非零基因，按全局顺序）+ 细胞内排序分箱（B=50）
ATAC 细胞：115 万 cCRE → 二值化 → 按基因组排序 → 1,998 个 patch（每个约 575 个 cCRE，补齐到 600）
           token = patch ID 嵌入 + Linear(二值 peak 向量)
配对：     [ATAC token ; RNA token]（≤ 约 4,000）
        │
12 层多路 block：共享 MHSA → 按输入类型选 FFN 专家 {R, A, RA}
        │
   ├─ RNA 解码器：被掩码的分箱值（MSE）
   └─ ATAC 解码器：每个 patch → 600 个 peak logit（对被掩码 peak 做 BCE）

分阶段预训练（共享 MHSA 一路继承）：
   Stage-R  ：纯 RNA，掩码 15%
   Stage-A  ：纯 ATAC，掩码 15%
   Stage-RA ：配对，掩码 50%；阶段 I 掩码 ATAC、RNA 可见，
              阶段 II 掩码 RNA、ATAC 可见
        │
在 <cls> 或 token 输出上接微调头：批次校正、融合、翻译、注释、扰动（仅 RNA）
```

### 3.2 Token 化

RNA 沿用 scGPT：对每个细胞的非零计数做等频分箱，使数值含义在细胞间可比；非零基因超过 2,000 个时做确定性下采样。ATAC 完全沿用 CLM-Access：通过按基因组顺序固定划分的 patch 保留全部 cCRE，跨染色体的 patch 被截断，peak 值二值化。下游数据集按"有重叠即映射"的规则把自己的 peak 映射到 1,154,464 个 cCRE 的参考上。

### 3.3 微调

在预训练编码器上加轻量头：批次校正和融合从 <cls> 嵌入回归高变基因表达（MSE）；翻译由观测模态预测目标模态（全 peak 集，或全部基因 / 2,000 个高变基因）；注释在融合嵌入上接分类器；扰动只用 RNA，以被扰动基因为条件回归扰动后的表达。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 批次校正 | PBMC D1–4（4 个批次）、BMMC D5（13 个批次）、PBMC D6–7；对比 MultiVI、scMoMaT、Multigrate、MIRA、scGPT | 每个基准上平均 NMI、bASW 和总分都最高；总分比多模态基线高 5.9–35.0%，比 scGPT 平均高 11.6%；零样本嵌入已经有意义 |
| 模态融合 | D1–7；对比 MultiVI、SCOIT、Multigrate、MIRA | 总分 0.730；ARI 0.658、NMI 0.716、cLISI 0.977、cASW 0.569；比基线高 1.8–16.4%；融合嵌入优于 CLM-X 自身的纯 RNA 和纯 ATAC 嵌入 |
| RNA → ATAC 翻译 | D1–7，80/20 划分，全 peak 集；对比 BABEL、MultiVI、CMAE | 7 个数据集 RMSE 都最低，平均 PCC 最高；AUROC 0.959，MultiVI 为 0.968 |
| ATAC → RNA 翻译 | 全部基因 / 2,000 个高变基因 | 7 个数据集中 6 个 PCC 最高（高变基因上 7 个全部最高），7 个 RMSE 全部最低；CMAE 平均 PCC 第二（0.787） |
| 细胞类型注释 | PBMC D1–4，80/20 划分；对比 Seurat WNN、scGPT、scBridge、scJoint | 准确率 91.88%、macro F1 88.24%（纯 RNA 86.86%、纯 ATAC 67.45%；WNN 85.44%、scGPT 74.94%、scJoint 58.14%）；能识别稀有的 IL1B+ 单核细胞（召回 82.35%），WNN、scGPT、scJoint 完全漏掉 |
| 未见过的遗传扰动 | Adamson、Replogle K562、Replogle RPE1；对比 GEARS、scGPT | 三个数据集 DE20 Pearson 都最好（比最佳基线高 0.003、0.020、0.129）；两个 Replogle 数据集 Δ Pearson 最好；Adamson 上与 GEARS 基本持平（0.742 对 0.747） |

值得记住的是多路主干上的交叉条件掩码重建：相比 CLIP 式对齐，它得到的是一个生成式的跨模态模型，翻译能力也随之提升；共享注意力则让单模态语料承担了大部分预训练。需要注意：引言里说配对预训练数据（来自 scCLIP 的 37 万个细胞）是模拟出来的配对；下游数据集都是标准 multiome 基准中的 PBMC/BMMC，且逐数据集微调；翻译只在数据集内部评估（细胞 80/20 划分），没有跨数据集；扰动任务只用到 RNA 分支，检验的是 RNA 预训练而非多模态能力，部分优势也非常小。

## 5. 相关工作

- **[CLM-Access](clm-access.md)**：同一课题组。CLM-X 原样复用其 280 万细胞的 ATAC 语料和 patch token 化，在此基础上加入 RNA 分支和融合专家。
- **[scGPT](scgpt.md)**：RNA token 化（基因 token + 细胞内分箱）的来源，也是批次校正、注释和扰动任务的基线。
- **[SCARF](scarf.md)**：主要对照。SCARF 用两个编码器，在 270 万真实配对细胞上以对比损失对齐；CLM-X 用一个共享注意力的编码器做生成式交叉条件掩码，主要依靠非配对语料，配对数据较少。
- **[scCLIP](https://openreview.net/pdf?id=KMtM5ZHxct)**：提供了配对预训练数据和最初的 patch 思路，是对比式 RNA–ATAC 模型的前身。
- **[BEiT-3](https://doi.org/10.1109/CVPR52729.2023.01838)**：CLM-X 把这个视觉–语言架构（多路 Transformer + 掩码数据建模）搬到了组学上。

## 6. 局限与思考

- 作者指出：固定长度打包（每个模态 2,000 个 token）会压缩信息，可能低估稀有特征；按基因组顺序切 patch 可能遗漏高阶和长程的调控组织；语料不均衡会带来表示偏差；长上下文融合代价高。
- 引言称 37 万配对细胞是来自 scCLIP 的"模拟"数据。如何模拟、融合专家学到的是真实的 RNA–ATAC 耦合还是模拟的伪影，正文没有讨论。
- 对测序深度高的细胞，按固定全局顺序排在前 2,000 个之后的非零基因会被丢弃，可能导致模型看到的基因有偏。
- 我读到的文本中没有给出代码仓库。
- 基准只有 PBMC/BMMC，对其他组织的泛化和跨数据集翻译都没有检验。
