# CLM-Access

> CLM-Access 把按基因组位置排列的 115 万个统一 cCRE 切成约 2,000 个固定 patch，每个 patch 一个 token，从而保留全部 cCRE 作为输入；再用 BCE 预训练一个小型 BERT 式 Transformer，重建被掩码的二值 peak。

| 速览 | |
|---|---|
| 架构 | Transformer encoder，8 个 block、256 维、8 头，FlashAttention-2；Transformer 部分约 1,200 万参数；单层线性 peak 解码器 |
| 输入 | 115 万个 cCRE 上的二值可及性，按基因组位置排序后切成 1,998 个 patch（每个约 575 个 cCRE）；token = patch ID 嵌入 + 该 patch 补齐后的二值 peak 向量的线性投影，外加 [CLS] |
| 训练目标 | 掩码 peak 重建（只掩码 peak 值，不掩码 patch token），在 peak 级别算 BCE |
| 参数量 | 约 1,200 万（Transformer 部分） |
| 训练数据 | Human-scATAC 数据库，约 280 万个细胞，映射到同一套 cCRE 参考 |

## 1. 问题与动机

scATAC-seq 有 10^5–10^6 个候选 cCRE，极度稀疏，取值近似二值，而且没有基因列表那样的标准区域参考。现有流程通常预先过滤掉 80% 以上的 cCRE（如 MultiVI、scButterfly 只保留高变 peak），造成信息损失。转录组基础模型以基因为 token，扩展不到百万个区域。作者想弄清楚怎样做 token 化、掩码和训练，才能得到一个用上全部 cCRE 的基础模型。他们报告说，直接照搬的做法（只保留可及 peak，或者筛选高变 peak）在他们手里都训练不起来。

## 2. 核心思路

- **对基因组切 patch，而不是以基因为 token。** 仿照 Vision Transformer，约 575 个相邻 cCRE 组成一个 patch token。无论数据多稀疏，序列长度都固定在约 2,000，而每个 cCRE 仍能通过 patch 的 peak 值嵌入被模型看到。与 TF-IDF 或去零值不同，这种做法不过滤任何区域，也不需要按批次重新计算。
- **粗 token、细损失。** 把 patch 内的 peak 求和会丢信息，训练效果也差；改为对每个 peak 单独二值化并保留，在每个被掩码的 peak 上算 BCE。只掩码 peak 值；连 patch token 一起掩码会让训练变得太难。

## 3. 方法

### 3.1 整体流程

```text
280 万细胞 ──统一 peak calling + 映射──> 细胞 × 115 万 cCRE 矩阵 ──二值化
        │ 按基因组位置排序 cCRE，切成 2,000 个 patch（每个约 575 个；
        │ 跨染色体的 patch 做调整 → 1,998 个 token）
        ▼
对每个 patch i：E_i = PatchEmb(i) + Linear(patch i 补齐后的二值 peak 向量)
序列：[CLS] E_1 ... E_1998
        │ 掩码部分 peak 值（保留 patch token）
        ▼
8 层 Transformer block（256 维、8 头、双向）
        │
   线性 peak 解码器 ──> 被掩码 peak 的概率（BCE）
        │
下游：[CLS] 嵌入 → 批次校正 / 注释 / RNA 预测 / RNA+ATAC 联合整合
```

### 3.2 设计探索

论文的主体是一组消融实验，在经 scCLIP 流程处理的 37 万个细胞上进行，以零样本嵌入的 NMI/ARI 评分：

- **二值化与 patch 大小**：不做二值化（直接求和强度）时训练几乎不收敛；patch 越小（token 越多）保留的信息越多，但代价越高。比较了 1k、2k、5k 个 patch 以及按 TAD 划分（14k）。
- **损失**：策略 1 先在 patch 内求和再二值化，在 patch 级别用 MSE 或 BCE；策略 2 对每个 peak 单独二值化，在 peak 级别用 BCE。策略 2 在序列长度只有 2,000 时就取得最好效果。
- **掩码方式**：同时掩码 patch token 和 peak 会变差，只掩码 peak 则训练稳定。
- **规模**：中等规模的模型效果最好，再加大收益递减；下游表现随预训练数据量大致线性提升。

### 3.3 下游微调

- 批次校正：先用零样本 [CLS] 嵌入，再加入批次信息微调。
- 多模态整合：把线性映射后的 ATAC 特征与 2,000 个高变基因的 RNA 特征拼接，加入模态标记 token；ATAC 重建任务与基于 [CLS] 恢复高变基因表达的任务加权联合优化。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 细胞类型注释 | GSE219281（约 7 万个细胞） | 准确率 0.764、macro F1 0.544；scATAnno 0.728 / 0.361，Cellcano 0.706 / 0.343 |
| 细胞类型注释 | GSE181346（约 7 万个细胞） | 准确率 0.747、macro F1 0.674；scATAnno 0.683 / 0.547，Cellcano 0.629 / 0.396 |
| RNA 表达预测 | 来自多组学基准的 PBMC 配对 multiome 数据 | Pearson 0.9175、RMSE 1.42；BABEL 0.9101 / 1.53，MultiVI 0.8845 / 3.58 |
| 批次校正 | 4 个 PBMC scATAC 数据集 | 零样本即优于 PCA 和 Harmony，加入批次标签微调后更好（以图展示） |
| 多模态整合 | 4 个数据集，对比 4 种方法（含 MultiVI、MIRA、Multigrate） | 总体最好（以图展示） |

有用的是设计研究本身：在近似二值、百万维的数据上，通过 patch 保留全部 peak、再配合逐 peak 的 BCE 损失，模型能训练好；patch 级聚合和联合掩码则不行。下游证据有限：每个任务只用一到四个数据集，基线少，也没有和其他 scATAC 基础模型比较（GET 被明确排除）；RNA 预测相对 BABEL 的优势很小，而且 Pearson 很可能主要反映基因之间的差异（文中没说明怎么算）；批次校正和整合只有图。

## 5. 相关工作

- **[scCLIP](https://openreview.net/pdf?id=KMtM5ZHxct)**：技术上最接近的前身，同样把 peak 划分为 patch 区域输入 Transformer，但训练数据小得多。CLM-Access 把 patch 思路用到预训练规模的基础模型上，消融实验也用了 scCLIP 处理过的数据。
- **[EpiAgent](epiagent.md) / [EpiFoundation](epifoundation.md)**：只把可及区域作为 token。CLM-Access 认为这样会丢信息（并报告这种输入训练不起来），转而通过 patch 保留全部 cCRE。
- **[ChromFound](chromfound.md)**：同样输入全基因组，但每个 OCR 一个 token，靠 Mamba 处理长度。CLM-Access 则以 575 个 peak 为一个 token 来缩短序列，用区域级分辨率换来极小的模型。
- **[CLM-X](clm-x.md)**：同一课题组的多模态后续工作，原样沿用 CLM-Access 的 280 万细胞语料和 patch token 化作为 ATAC 分支，再通过多路 Transformer 加入 scRNA-seq。

## 6. 局限与思考

- Patch 是按基因组顺序固定切出的约 575 个 cCRE，边界没有生物学含义（试过 TAD 划分但未采用）；token 嵌入以 patch 为单位，区域级解释只能间接进行。
- cCRE 参考是固定的，新数据集必须映射过去；数据库构建细节放在补充材料中，我手头没有。
- 文中没有交代掩码比例、解码器如何从 token 输出映射到每个 patch 约 575 个 peak、零样本评估的具体协议。文中还提到"cCRE and ranking embedding layers"，与其他地方描述的 patch 嵌入加 peak 值嵌入似乎不一致。
- 只覆盖人类数据，跨物种统一和更多模态被列为未来工作。
- 比较 patch 大小、损失、掩码和规模的表格在文本提取中被打乱，我只能记录定性结论。
