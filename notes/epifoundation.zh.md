# EpiFoundation

> EpiFoundation 只把细胞中非零的 peak 输入 Transformer 来学习 scATAC-seq 细胞嵌入，并在配对的 10x Multiome 数据上做跨模态监督预训练：从 peak 集合预测同一细胞中哪些基因表达（peak-to-gene 对齐）。

| 速览 | |
|---|---|
| 架构 | Transformer encoder（6 个 FlashAttention-2 block，512 维），[CLS] 作为细胞嵌入，预训练时拼接批次嵌入，在基因嵌入上接 MLP 解码器 |
| 输入 | 二值化 peak × 细胞矩阵中该细胞可及 peak 的集合（peak ID 嵌入 + 染色体嵌入），每个细胞最多 12,000 个 peak |
| 训练目标 | 每个细胞采样 8,000 个基因（表达与不表达各半），预测其二值表达 |
| 参数量 | 论文未报告 |
| 训练数据 | MiniAtlas：10 万多个 10x Multiome 细胞（ATAC + RNA 配对），19 种组织、56 种细胞类型，统一 call 出的 peak 集 |

## 1. 问题与动机

scATAC-seq 每个数据集有 10^5–10^6 个 peak，而且极度稀疏（二倍体细胞每个位点最多两份 DNA）。全部 peak 都编码代价太大，在如此稀疏的二值数据上靠掩码学习 peak 之间的相关性也很难。现有 scATAC 方法大多是专用工具（SCALE、SCATE、AtacWorks、BAVARIA、MultiVI）；GET 在 pseudobulk 层面工作，放弃了单细胞分辨率。作者希望做一个单细胞 ATAC 基础模型，其细胞嵌入可以支撑注释、批次校正和表达预测。

## 2. 核心思路

- **只用非零 peak。** 作者认为知道"哪些 peak 是开放的"就足以表示一个细胞。去掉零值后序列短、信息密度高；最大长度设为 12,000，95% 以上的细胞能保留全部可及 peak。
- **用基因表达而不是掩码 peak 作为预训练目标。** 模型不重建稀疏的 peak，而是预测同一细胞配对的二值 RNA 谱。表达更稠密，也更贴近表型，迫使细胞嵌入编码染色质状态中与转录相关的部分。这就是跨模态的"peak-to-gene 对齐"。

## 3. 方法

### 3.1 整体流程

```text
10x Multiome 样本 ──Cell Ranger ARC──> fragments + RNA 计数
   合并后 MACS2 call peak ──Signac──> peak × 细胞，二值化（A）
   RNA ──归一化、log──> 二值化表达（B_binary）

细胞 i：非零 peak 集合 P_i+（≤12,000，超出则随机下采样）
   Z_i = PeakEmb(P_i+) + ChrEmb(chr(P_i+))     前置 [CLS]
        │
   6 层 Transformer block（FlashAttention-2）
        │
   z_c = [CLS]  ──拼接── 批次嵌入 z_b（仅预训练）
        │
   广播后与 8,000 个采样基因的 GeneEmb(g) 拼接
        │
   解码器 D_pre ──> P(基因表达)（0/1 基因各半）

微调：z_c → 细胞类型（交叉熵）
      z_c → 每个基因的 10 级表达分箱（对分箱编号做 MSE）
```

### 3.2 预训练

- 每个细胞采样 8,000 个基因，表达与不表达各占一半，避免二值目标被零值主导。
- 仿照 scGPT，批次嵌入只在预训练时拼接到细胞嵌入上，使 [CLS] 嵌入本身尽量不含批次信息。
- 6 个 block，嵌入维度 512，训练 140 个 epoch，batch size 8，梯度累积 20 步。

### 3.3 微调

- 注释：从 z_c 解码到细胞类型标签。批次校正评估用的就是注释微调后模型的嵌入。
- 表达预测：原始计数归一化后离散为 10 个等级，从 z_c 预测，用 MSE 损失。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 细胞类型注释 | Kidney、PBMC、BMMC、ALLTissue 的微调 / 测试划分 | ACC 0.914 / 0.884 / 0.762 / 0.842；macro F1 0.708 / 0.630 / 0.503 / 0.693。该任务没有报告基线 |
| 批次校正 | 3 种组织；对比 scANVI、Harmony、LIGER、peak PCA；scIB 指标（ISO、NMI、ASW、cLISI、GC、ASW_batch） | 多数指标和数据集上最优 |
| 表达预测 | 蛋白编码基因；对比 Signac Gene Activity | Pearson 0.478 / 0.399 / 0.442 / 0.406（PBMC / BMMC / Kidney / ALLTissue），Gene Activity 为 0.164 / 0.178 / 0.202 / 0.180；MSE 也更低 |
| 消融 | Kidney 批次校正 | 去掉批次嵌入或染色体嵌入，NMI 和 ASW_batch 都下降 |

值得记住的是跨模态预训练：有配对数据时，用表达监督 ATAC 嵌入是注入表型相关信号的廉价办法，也绕开了在近似二值的数据上做掩码重建。但评估比较单薄：注释任务没有基线；表达预测只和 Gene Activity 这种弱启发式比，没有对比 BABEL 等学习型跨模态模型；批次校正用的是经细胞类型标签微调后的嵌入，相对 Harmony、PCA 这类无监督基线占了便宜。

## 5. 相关工作

- **[scGPT](scgpt.md)**：批次嵌入技巧的来源，表达解码器中"分箱 + 基因嵌入"的思路也来自这一路线。
- **[GET](get.md)**：文中引用的主要先行染色质基础模型；EpiFoundation 强调自己保留了单细胞分辨率。
- **[EpiAgent](epiagent.md)**：同样只把可及区域作为 token，但在固定 cCRE 词表上按 TF-IDF 排序，且只用 ATAC 预训练；EpiFoundation 用的是来自统一 peak 集的无序集合，并用配对 RNA 监督。
- **[ChromFound](chromfound.md)**：对零值的立场相反（保留全部 OCR，零值和非零值一起掩码），并以坐标代替词表。

## 6. 局限与思考

- Peak 词表就是在 MiniAtlas 合并数据上 call 出的 MACS2 peak 集。新数据集必须把 fragments 重新定量到这套 peak 上，词表外的 peak 如何处理，文中没有讨论。
- 预训练依赖配对 multiome 数据，语料因此被限制在约 10 万个细胞，对"基础模型"而言偏小。能否扩展到非配对的 ATAC 图谱还不清楚。
- 输入被二值化，丢掉了计数信息；peak 除染色体外没有显式的基因组位置，Transformer 能否利用相邻 peak 的关系不清楚。
- 没有评估零样本能力，所有下游任务都在预训练所用组织的划分上微调。
- 消融只覆盖一个数据集（kidney）的一个任务；论文的核心主张是 RNA 监督目标优于掩码 peak 目标，但没有针对这一点做消融。
