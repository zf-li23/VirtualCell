# PertFormer

> PertFormer 是一个 30 亿参数、以基因为中心的模型：根据某基因 TSS 上下游 ±300 kb 内所有可及元件的 DNA 序列和染色质可及性，预测该基因在单个细胞中的表达。它先在 bulk ENCODE 表观组上预训练，再在配对的单细胞 multiome 数据上预训练，因此可以通过编辑可及性输入（抹去增强子、在 TF motif 处删除或插入 ATAC 信号）零样本地模拟扰动。

| 速览 | |
|---|---|
| 架构 | 两个模块、三个约 10 亿参数的 Transformer block（20 层，d_model 2048）。**Elementary**：1,024 bp 元件按 128 bp 分箱，输入 DNA + 表观信号 → 元件嵌入；**Regulatory**：基因周围最多 150 个元件嵌入，加 TSS 距离嵌入、注意力池化和带 cross-attention 的 Transformer → 基因表达 |
| 输入 | 每个基因、每个细胞：TSS ±300 kb 内的共识 scATAC peak，各带 DNA 序列和可及性信号；Elementary 预训练还用到 7 种 bulk track（H3K4me3、H3K4me1、H3K27ac、H3K27me3、H3K9ac、DNase、CTCF） |
| 训练目标 | Elementary：从选出的组学通道自监督地预测保留（Preserved）通道，并做掩码重建；Regulatory：冻结 Elementary，从 DNA + scATAC 回归单细胞基因表达 |
| 参数量 | 约 30 亿 |
| 训练数据 | bulkMultiomeCorpus-55b（ENCODE，34 种细胞系与组织，>550 亿 bp）与 scMultiomeCorpus-1.5b（10x Multiome，约 100 万个细胞、15 亿个基因 × 细胞配对样本） |

## 1. 问题与动机

扰动实验（CRISPRi、Perturb-seq）覆盖的基因和细胞类型都很少，现有模型又各缺一块。DNA 模型（Enformer、Borzoi）能模拟序列突变，却模拟不了表观修饰或针对基因的扰动；转录组基础模型做 in silico 扰动时只改动极少数输入基因（不到 0.1%），零样本下输出几乎不变，通常还需要在稀缺的扰动数据上微调；GET 这类多组学模型用 motif 和可及性，却忽略了长序列上下文，以及单细胞测不到的组蛋白和 TF 特征。作者想要一个模型，把 bulk 表观组的丰富信息与单细胞异质性结合起来，不做任何任务特定训练就能预测扰动效应。

## 2. 核心思路

- **以基因为样本，以编辑输入表示扰动。** 每个训练样本是一个细胞中的一个基因：输入它的顺式调控邻域（±300 kb 内元件的 DNA + 可及性），输出它的表达。样本数因此扩大到基因 × 细胞的量级（15 亿），扰动也变成对输入的直接干预，带有因果意味：沉默增强子就是把它的 ATAC 置零；TF 敲除就是删除该 TF motif 位点的 ATAC，敲入则是在 motif 位点插入信号。
- **通过冻结的元件编码器，把 bulk 知识迁移到单细胞。** Elementary 模块在 ENCODE 上学习 DNA 与某一种实验信号如何关联到其他信号（例如由 DNase + 序列预测组蛋白标记）。冻结后用于 scATAC + DNA，就能把隐含的组蛋白和 TF 结合特征带进测不到这些信号的单细胞。

## 3. 方法

### 3.1 整体流程

```text
                PertFormer-Elementary（在 bulk ENCODE 上预训练，之后冻结）
1,024 bp 元件：DNA + {DNase/ATAC、H3K4me3、H3K4me1、H3K27ac、
               H3K27me3、H3K9ac、CTCF} 的任意子集
  → 多组学嵌入 + position-1 嵌入（128 bp 分箱）
  → Transformer-1（逐分箱特征）→ 对各分箱 [CLS] 做 Transformer-2
  → 元件嵌入

                PertFormer-Regulatory（在单细胞 multiome 上预训练）
基因 g、细胞 c：TSS ±300 kb 内的共识 scATAC peak（≤150 个元件）
  → 每个元件 Elementary(DNA + scATAC) → 注意力池化
  → + TSS 距离嵌入（取代位置嵌入）
  → 元件之间做 cross-attention 的 Transformer block
  → 两层 MLP → g 在 c 中的表达

零样本用法：注意力分数（元件 → 基因的重要性），
            注意力特征（细胞聚类、主调控因子），
            编辑 ATAC 输入做 in silico KO/KI
```

### 3.2 预训练

- **Elementary**：把元件的各组学通道随机分为 Selected 和 Preserved 两组，模型从 Selected 预测 Preserved，同时 Transformer-1 在 Selected 组上做掩码重建，学会用手头已有的信号补全缺失的实验类型。
- **Regulatory**：冻结 Elementary，在 scMultiomeCorpus 上从 DNA + scATAC 预测单细胞基因表达，参数在所有基因间共享。留出 10% 的细胞做验证、10% 做测试，以单细胞表达 PCC 收敛为早停条件。

### 3.3 零样本读出

- **Attention Score**：由注意力得到的各元件对某基因的重要性，用于给增强子–基因对排序、寻找功能元件。
- **Attention Feature**：细胞在所有基因上的调控谱，用于聚类，并在高注意力区域做 motif 分析以找出细胞类型特异的 TF。
- **In silico 扰动**：编辑选定位点的 ATAC 信号，将预测表达与野生型比较。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 功能元件识别 | Attention Score 与 B 细胞主调控因子（PAX5、EBF1、POU2F2）ChIP-seq 对比 | 预训练中见过的细胞平均 SCC 0.810；未见过的 CRC 肿瘤细胞与 SP1/FOSL1 ChIP-seq 的 SCC 为 0.783，pseudobulk scATAC 信号为 0.582 |
| 细胞聚类与 GRN | PBMC 的 Attention Feature | 与 scRNA 注释的一致率 80.9%；找回已知主调控因子（PAX5、EBF1、TCF7、LEF1、CEBPB、IRF8、EOMES、TBX21 等）；GRN 与 SCENIC+ 重合 46.7% |
| 增强子–基因对 | K562 CRISPRi-FlowFISH、VISTA 小鼠增强子；对比 ATAC、H3K27ac、线性回归、Enformer、SCARlink、GET | 相对最佳现有方法，auPRC 平均提升 60.3%（不同距离区间 11.2–160.3%）和 116.4%（10.7–350.4%） |
| 增强子 / 抑制子 KO | K562 中经 CRISPRi 验证的增强子–基因与抑制子–基因对 | 上调基因 78.2%、下调基因 79.5% 方向正确；macro-F1 0.759；PCC_delta 0.525 |
| TF KO / KI | ENCODE TF 敲除、Norman Perturb-seq（KI）；对比 SCENIC+、scGPT、scFoundation | macro-F1 0.789（KO）、0.754（KI）；PCC_delta 0.768 和 0.690；零样本基线 macro-F1 < 0.5、PCC_delta < 0.15；零样本 PertFormer 比在 Perturb-seq 上微调过的基线好 14.8–29.9%；随机位点对照没有信号 |
| 重编程 | 在成纤维细胞、心肌细胞、B 细胞中敲入 OSKM；对比 Geneformer、scFoundation | DEG 方向平均 macro-F1 0.795；与 hESC 的余弦相似度从 0.215 升到 0.747；小鼠 NPC 中 33.78% 的细胞达到类 mESC 状态 |
| 癌症靶点 | 预测 THAP2（TNBC）和 ZIK1（卵巢癌）为新的促癌 TF | siRNA 敲低使表达谱向正常上皮靠拢，增殖和迁移下降；低表达与更好的生存相关 |

值得记住的是：把表达建模为顺式调控输入的函数，扰动就成了对输入的直接编辑，零样本预测因此真的会有变化，而基因 token 模型只改动少数输入 token，输出几乎不动。需要谨慎的地方：TF KO/KI 被简化为在 motif 位点编辑可及性，这个假设很强（忽略了 TF 表达，也忽略了可及性没有编码的反式效应）；提升大多以相对最佳基线的百分比报告，基线实现细节在补充材料里；主调控因子、肿瘤状态转变等分析偏定性。

## 5. 相关工作

- **[GET](get.md)**：最接近的前身。两者都在长窗口内从染色质背景预测表达；GET 用 pseudobulk 细胞类型上经 motif 打分的 peak，PertFormer 用原始 DNA 加 bulk 预训练的元件嵌入，按单细胞、按基因建模，规模大约两个数量级。GET 是它在增强子–基因任务上的基线之一。
- **[Enformer](https://doi.org/10.1038/s41592-021-01252-x) / [Borzoi](https://doi.org/10.1038/s41588-024-02053-6)**：覆盖相近窗口的序列到功能模型，但输入里没有细胞特异的可及性，因此无法在特定细胞中模拟表观或 TF 扰动。
- **[scGPT](scgpt.md)、[scFoundation](scfoundation.md)、[Geneformer](geneformer.md)**：扰动和重编程任务中的转录组基线。PertFormer 的论点是，基因 token 模型只学到基因之间的相关性，对零样本编辑几乎没有反应。
- **[SCARF](scarf.md)** 等 RNA+ATAC 模型：同样使用配对 multiome 数据，但把整个细胞作为建模对象，而不是某个基因的顺式调控邻域。

## 6. 局限与思考

- 单细胞输入只有可及性，组蛋白和 TF 信息来自在 bulk 细胞系上训练的编码器，迁移到原代单细胞时有多可靠，没有直接检验。
- 扰动被建模为可及性的变化，TF 敲入就是在 motif 位点"插入最高的 ATAC peak"。不通过可及性起作用的效应无法表示；而且每个基因独立预测，除共享输入外，基因之间没有反式传播。
- 每个基因、每个细胞都要让约 30 亿参数的模型处理最多 150 个元件，全基因组、全细胞推理代价很高，正文没有讨论计算成本。
- 基准依赖作者自己运行的基线，细节在补充材料；摘要中 20.9–480.2% 这样的相对提升，没有绝对数值很难判断。
- 作者在补充材料中报告，更大的模型、更多数据、更长输入都有帮助，我没有核对这些曲线。
