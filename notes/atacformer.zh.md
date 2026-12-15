# Atacformer

> Atacformer 是一个轻量级 Transformer：把固定共识词表中的基因组区间当作离散、不带位置信息的 token，用 ELECTRA 式的替换 token 检测做预训练。它同时输出细胞嵌入和单个区域的上下文嵌入，可以直接处理 fragment 文件或 bulk BED 文件，还能与 Geneformer 组合做 RNA–ATAC 对比对齐（CRAFT）。

| 速览 | |
|---|---|
| 架构 | token 嵌入 + 堆叠的 Transformer encoder，不加位置编码；细胞嵌入 = token 嵌入的均值池化 |
| 输入 | 细胞可及区域的无序集合，按区间重叠映射到 890,704 个区域组成的共识词表；上下文窗口 8,192 个 token，超出时随机下采样 |
| 训练目标 | 替换 token 检测：45% 的 token 被随机词表 token 替换，逐 token 做二元交叉熵 |
| 参数量 | 论文未报告；强调远小于 EpiAgent |
| 训练数据 | 120 万个细胞、约 100 亿 token、30 种组织的 scATAC-seq 图谱 |

## 1. 问题与动机

公共数据库里已有近 1 万个 scATAC-seq 实验，但常用工具（ArchR、SnapATAC2、cisTopic、SCALE、scBasset）都针对特定任务和数据集，不能复用共有的知识。作者认为最早的 scATAC 基础模型 ChromFound 和 EpiAgent 存在几点局限：只能处理单细胞矩阵，不支持 bulk 区域集；只给出细胞级表示，没有区域级表示；模型很大（文中称 EpiAgent 超过 10 亿参数）；也没有与 scRNA-seq 做对比整合。Atacformer 想做到通用、快速，并在单个区域层面可解释。

## 2. 核心思路

- **区域是词，细胞是词袋。** 一个细胞（或任意 BED 文件）就是它所重叠的词表区域集合，不需要计数矩阵、peak calling 或位置，只要区间。token 化依靠 Rust 写的快速区间重叠 tokenizer（gtars），因此可以直接从 fragment 文件生成嵌入。
- **用 ELECTRA 代替掩码语言模型。** 词表有 89 万个 token，MLM 需要巨大的 softmax；而且细胞是无序集合，MLM 会错误地惩罚"预测对了 token 但放错了位置"的情况。替换 token 检测是逐 token 的二分类，两个问题都绕开了。
- **刻意不用位置编码**，迫使模型从数据中学习共可及关系，而不是依赖基因组顺序。

## 3. 方法

### 3.1 整体流程

```text
fragments / peaks / BED 文件
        │ 与共识 universe（890,704 个区域）求区间重叠
        ▼
token 集合 I_c（≤8,192，随机下采样）
        │ ELECTRA 扰动：每个 token 以 0.45 的概率被随机词表 token 替换
        ▼
token 嵌入（无位置编码）→ L 层 Transformer encoder
        │
   ├─ 预训练：逐 token 头 → P(被替换)（BCE）
   ├─ 区域嵌入（逐 token 的上下文嵌入）
   └─ 细胞嵌入 = 均值池化
        │
微调变体：
   atacformer-ctft：在细胞类型上用 triplet loss（Luecken2021 PBMC multiome）
   atacformer-bb  ：在约 35,000 个 bulk BED 文件上继续 ELECTRA 预训练
   CRAFT          ：Atacformer + Geneformer 双塔，CLIP 式对比训练
                    （约 106,000 个 multiome 细胞），外加小型 RNA 解码器
```

### 3.2 Token 化与词表

词表是由统一处理后的图谱构建的、互不重叠的共识区域"universe"。任何输入区间只要与某个词表区域重叠，就映射到该 token。噪声大、因数据集而异的 peak 由此被标准化成固定的 token 集合；bulk ATAC、ChIP-seq、DNase 的 BED 文件也用同样的流程处理。

### 3.3 微调

- **细胞类型微调（ctft）**：仿 SBERT，在均值池化后的嵌入上用 triplet loss（anchor、同类正例、异类负例，margin 1.0）。
- **CRAFT**：Atacformer 与 Geneformer 都从预训练权重初始化，做对比训练，使同一细胞配对的 ATAC 与 RNA 谱在共享潜空间中对齐；再用一个小型前馈解码器从对齐后的 ATAC 嵌入预测 RNA 表达。
- **Bulk（bb）**：在 BEDbase 文件上继续做替换检测预训练，然后在文件嵌入上训练 XGBoost 分类器，补全缺失的细胞系元数据。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 未见数据集聚类 | 3 个 PBMC 数据集（其中一个由 ENCODE bulk ATAC 模拟）和一个脑数据集，均未参与训练；K-means 后算 ARI/AMI/homogeneity | atacformer-base 在 PBMC 上偏弱；细胞类型微调使 PBMC 上的 ARI 提升约 15%；在脑数据上 base 反而胜过 ctft（ctft 只用血液数据微调）；CRAFT 在各数据集上都很好 |
| 速度 | 与 PCA、SnapATAC2、SCALE、scEmbed、EpiAgent 比聚类耗时 | 速度名列前茅，仅次于 scEmbed；PBMC5k 上 CRAFT 的 ARI 最好、吞吐最高；从 fragments 出发端到端比 SnapATAC2/ArchR 快约 80%；token 化加嵌入比 EpiAgent 快约 2.5 倍 |
| 上下文截断 | 改变每个细胞采样的 token 数 | 截断不严重时聚类表现保持稳定 |
| Bulk BED 文件 | 约 10,000 个 BEDbase 文件；用 XGBoost 补全细胞系 | 嵌入按实验类型和细胞系聚类；在 275 个以上细胞系上补全缺失细胞系，F1 0.85、准确率 86%（标签由文件描述推断） |
| 区域嵌入 | 到 promoter-like（pELS）中心的距离与 TSS 距离 | TSS distribution score 为正，打乱对照为零；Spearman ρ = 0.30（CD14+ 单核）和 0.29（naive B） |
| 隐性启动子（icTSS） | 注释上远离 TSS、嵌入却靠近 pELS 中心的区域 | 在细胞类型匹配的 H3K4me3 peak 中富集 6.33 倍（单核）和 6 倍（B 细胞），经验 p < 0.001 |
| 跨模态 | CRAFT RNA 解码器用于未见的 PBMC5k ATAC | 插补出的 marker（LYZ、MS4A1、CD3E、GNLY）在对应谱系中升高（定性） |

最有特色的贡献是区域级输出：单个区域的上下文嵌入让作者找到了疑似未注释的启动子，这是细胞级模型难以直接做到的。论文也是一项实用的工程成果（输入 fragments、输出嵌入，速度快）。需要注意：聚类基准以 PBMC 为主，标签由作者自己的 scEmbed 流程迁移得到；base 模型不经有监督微调在 PBMC 上没有竞争力；批次校正只做了可视化评估；ChromFound 因代码未公开被排除在基准之外；正文中许多结果只有图，没有完整数值表。

## 5. 相关工作

- **[EpiAgent](epiagent.md)**：主要基线。两者都把细胞映射到固定的区域词表，但 EpiAgent 按 TF-IDF 排序、使用 rank 嵌入、模型大得多；Atacformer 用无序集合、不加位置、ELECTRA 预训练，报告速度更快，可视化整合效果相当。
- **[ChromFound](chromfound.md)**：相反的设计：没有词表，用坐标嵌入和连续值，靠 Mamba 覆盖全基因组。Atacformer 主张离散 token，以换取区域层面的可解释性。
- **[Geneformer](geneformer.md)**：CRAFT 中的 RNA encoder。Atacformer 在染色质这一侧采用了不依赖排序的对应设计，两者以 CLIP 方式结合。
- **[scEmbed](https://doi.org/10.1093/nargab/lqae073) / [region2vec](https://doi.org/10.1093/bioinformatics/btab439)**（同一课题组）：Word2Vec 式的区域嵌入，Atacformer 在其基础上换成了上下文化的 Transformer。

## 6. 局限与思考

- 作者指出，没有位置编码可能不利于需要空间分辨率的任务（如远程增强子–启动子关联）；固定词表也限制了跨基因组版本和跨物种的迁移。
- 多模态评估只在注释良好的数据集上做，没有评估噪声大或质量差的场景。
- Token 化是二值的（重叠或不重叠），fragment 计数和区域长度都被丢掉。
- 我读到的正文中没有给出模型规模（层数、隐藏维度、参数量），因此与 EpiAgent 的效率对比难以量化。
- CRAFT 的跨模态能力只有定性展示（UMAP、marker 热图），没有与 BABEL 等基线比较的 RNA 预测定量指标。
- 论文提到了 gtars tokenizer 和 geniml 包，但没有点明专门的 Atacformer 模型仓库，模型代码放在哪里并不明确。
