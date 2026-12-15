# AIDO.Cell

> 沿用 scFoundation 的数据和 read-depth-aware 目标，但把稀疏 encoder / Performer decoder 换成普通的稠密 Transformer encoder，一次性对全部 19,264 个基因做注意力（借助 FlashAttention-2 才可行），并训练了 3M 到 650M 参数的一系列模型，研究单细胞掩码回归的规模扩展规律。

| 速览 | |
|---|---|
| 架构 | 双向稠密 Transformer encoder（BERT 式），LayerNorm + SwiGLU，不用 dropout；3M / 10M / 100M / 650M（650M：32 层、隐藏维 1,280、20 头） |
| 输入 | 完整转录组 19,264 个基因，不截断；xTrimoGene 的 auto-discretization 表达值嵌入；外加源（S）和目标（T）总计数 token |
| 训练目标 | Read-depth-aware 掩码表达回归（MSE），掩码 30% 的非零值和 3% 的零值 |
| 参数量 | 3M、10M、20M、30M、50M、100M、650M（规模系列；下游只评估 100M） |
| 训练数据 | 约 5,000 万个人类细胞，来自 100 多种组织（9,630 亿基因 token），沿用 scFoundation 整理的数据列表 |

## 1. 问题与动机

基准测试显示，线性模型常常能追平甚至超过单细胞基础模型。作者重新审视原因，提出两个可能的解释：

- **规模。** NLP 中的语言模型直到扩展到数十亿参数后才超过有监督模型，而单细胞模型一直停留在 1 亿参数左右或更小。
- **上下文被截断。** 多数模型为了适应较短的上下文而丢弃或抽样基因，掩码建模学到的是不完整的条件分布，也丢掉了被抑制基因所携带的信息。保留全部基因的模型（scBERT、scFoundation）依赖 Performer 之类的近似注意力，而已有研究表明这类方法不遵循 Transformer 的规模定律；次平方复杂度的替代方案又带有因果性或序列顺序等归纳偏置，与无序的基因集合不匹配。

AIDO.Cell 定位为更大的"AI-driven Digital Organism"中的转录组模块，明确目标是检验：在大规模下，对整个转录组做稠密注意力能否得到更好的表示。

## 2. 核心思路

- **对每个基因做稠密注意力。** 不做稀疏编码，也不用核近似：每个细胞是一个 19,264 长度的序列，做完整自注意力。FlashAttention-2（在 SRAM 中分块计算，使显存随序列长度线性增长）和 bf16 让训练成为可能；计算量仍是平方级，作者认为这是一次性成本，之后可以直接使用或用 LoRA 微调来摊薄。
- **保留表达值建模中有效的部分。** 用 xTrimoGene 的 auto-discretization 保持表达值连续；用 scFoundation 的 read-depth-aware（RDA）目标让模型对测序深度稳健。
- **按细胞而不是按 token 组 batch。** 每个 batch 包含 1,024 个完整转录组；按 10–20% 的非零比例计算，相当于约 200–400 万个非零基因 token，与常见 MLM 的 batch 规模相当。

## 3. 方法

### 3.1 整体流程

```text
原始表达谱 X_raw（19,264 个基因）
   │ 以 0.5 概率做 beta-binomial 下采样，b ~ Beta(2,2) → X
   │ 否则 X = X_raw
   │ S = X 的 log 总计数，T = X_raw 的 log 总计数
   ▼
X → auto-discretization 表达值嵌入（+ 基因身份），追加 S、T
   │ 掩码 30% 的非零位置和 3% 的零值位置
   ▼
稠密 Transformer encoder，对全部 19,266 个 token 做完整注意力
（FlashAttention-2、bf16、SwiGLU、LayerNorm）
   │
   ▼
在被掩码位置预测 X_raw（MSE）
```

### 3.2 训练

所有模型训练 3 个 epoch（150,000 步），余弦学习率、5% 预热，100M 和 650M 的峰值学习率为 3e-4，AdamW（β = 0.9、0.95，weight decay 0.01），batch size 1,024 个细胞。100M 模型在 256 张 H100 上训练 3 天，650M 模型 8 天；由于单个模型能放进一张 GPU，基于 Megatron-LM Core 只用了数据并行。留出 10 万个细胞作为验证集。

### 3.3 规模研究

在 3M、10M、20M、30M、50M、100M 和 650M 七个规模上训练模型，超参数完全相同，只改变模型大小。

### 3.4 下游评估方式

为与 scFoundation 对齐，细胞类型注释时微调最后一层 encoder 加两层 MLP 头，使用加权交叉熵和相同的数据划分；扰动预测则把每个基因的表示作为 GEARS 的节点特征。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 规模扩展 | 3M → 650M，验证集 MSE | 损失随规模下降，但 100M 之后改善趋缓；没有观察到 NLP 那样清晰的幂律 |
| Zero-shot 聚类 | Zheng68K，在 100M 模型嵌入上做 Leiden，对比 scFoundation 和 scVI | ARI、NMI、silhouette 都高于两者（数值见图） |
| 细胞类型注释 | macro F1，Zheng68K / Segerstolpe | AIDO.Cell 100M 0.761 / 0.910；scFoundation 0.736 / 0.914；CellTypist 0.725 / 0.812；scBERT 0.67 / 0.67 |
| 扰动预测 | Norman et al. 数据上的 GEARS，差异基因 MSE（1 unseen / 0/2 / 1/2 / 2/2 unseen） | AIDO.Cell 0.187 / 0.118 / 0.201 / 0.232；scFoundation 0.189 / 0.129 / 0.192 / 0.216；GEARS 0.222 / 0.158 / 0.245 / 0.240 |

最有价值的发现既是正面的也是负面的：用稠密架构和 5,000 万细胞训练，超过 1 亿参数后验证损失几乎不再明显改善。作者把原因归结为不可约的生物/技术噪声，或者 MSE 的扩展性不如交叉熵，这指向数据质量和多样性才是瓶颈。下游任务上，AIDO.Cell 100M 与 scFoundation 100M 大致持平（Zheng68K 注释和部分扰动划分更好，其他略差），所以"稠密注意力优于稀疏编码"的结论并不确定。650M 模型没有做下游评估。

## 5. 相关工作

- **[scFoundation](scfoundation.md)**：AIDO.Cell 复用了它的预训练语料、RDA 目标、表达值嵌入、下游评估方式和数据划分；改动在于用稠密全注意力 encoder 取代稀疏 encoder 加 Performer decoder。它也是主要基线。
- **[xTrimoGene](xtrimogene.md)**：auto-discretization 的来源，也是 AIDO.Cell 有意摆脱的架构。
- **[scBERT](scbert.md)** / **[scHyena](schyena.md)**：同样保留完整转录组，但使用近似（Performer）或次平方（Hyena）算子，正是 AIDO.Cell 所反对的归纳偏置。
- **[Geneformer-V2](geneformer-v2.md)**：平行的规模研究（在约 1.04 亿细胞上训练到 3.16 亿参数），与 AIDO.Cell 不同，它在基于排名的交叉熵目标下报告了规模定律。

## 6. 局限与思考

- 下游评估只覆盖 100M 模型和三类任务，都是现成基准（Zheng68K、Segerstolpe、Norman），优势不大，超参数搜索也很小。
- 100M 之后的平台期没有得到解释；论文提到噪声或 MSE 目标，但没有实验区分这两种原因。
- 每个细胞约 19,000 个 token 的稠密注意力在推理时同样昂贵，论文没有报告推理成本。
- zero-shot 聚类所用的细胞嵌入如何池化，文中没有说明。
- 语料只有人类数据，且与 scFoundation 完全相同，所以收益不可能来自新数据；更多样的数据能否恢复规模效应，仍是开放问题。
