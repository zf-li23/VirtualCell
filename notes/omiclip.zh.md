# OmiCLIP

> 一个 CLIP 式双塔模型：把 H&E 组织图块与配对 Visium spot 的高表达基因组成的"基因句子"对齐，并以此为底座搭建 Loki 平台，完成组织对齐、注释、细胞类型分解、检索和表达预测。

| 速览 | |
|---|---|
| 架构 | 沿用 CoCa 设置的对比学习双塔：ViT 图像编码器（输入 224×224）+ causal masking Transformer 文本编码器（76 token） |
| 输入 | 裁剪到 Visium spot 大小的 H&E 图块；该 spot 表达最高的 50 个基因符号按表达排序拼成的句子（去除管家基因） |
| 训练目标 | 图块与基因句子之间的图文对比损失 |
| 参数量 | 论文未报告 |
| 训练数据 | ST-bank：220 万对图块–转录组，来自 113 项研究、1,007 个 Visium 样本、32 个器官；单张 A100 训练 20 个 epoch |

## 1. 问题与动机

病理基础模型（UNI、GigaPath）只看图像，视觉–语言模型（PLIP、CONCH）配的是文字描述，缺少分子层面的信息；单细胞基础模型又完全不看组织形态。把组织学和组学结合起来的已有方法大多针对单一任务。作者想要一个预训练模型，把组织图像和转录组放进同一个空间，这样 scRNA-seq、bulk RNA-seq 乃至一份 marker 基因列表都能直接拿来解读 H&E 图像，3D 组织重建、以图像替代测序等下游工具也能共用同一个底座。

## 2. 核心思路

把 spot 的转录组当作文本。沿用 [GenePT](genept.md) 和 [Cell2Sentence](cell2sentence.md) 的做法，每个 spot 写成一串按表达排序、空格分隔的基因符号。作者认为用排序（类似 [Geneformer](geneformer.md)）而不是原始计数能减轻批次效应和测序深度的影响。转录组变成句子之后，就可以直接套用图文对比学习框架；公开的 Visium 数据天然提供了严格配准的图块–转录组对。

第二个思路是：对齐后的嵌入空间本身就是产品。Loki 的每个模块其实都是简单甚至经典的算法（点集配准、Tangram 式反卷积、近邻检索、相似度加权平均），只是输入从原始表达或像素换成了 OmiCLIP 嵌入。

## 3. 方法

### 3.1 整体流程

```text
Visium spot ──► 前 50 个基因（排序、去管家基因）──► "MYH7 TNNT2 ACTC1 ..." ──► 文本编码器 ─┐
                                                                                     ├─► 对比对齐（768 维）
spot 处 H&E 图块（224×224）──────────────────────────────────────────────► ViT 编码器 ─┘

基于共享空间的 Loki 模块：
  Align     ：两张切片（ST 或 H&E）的嵌入 ──► coherent point drift 配准
  Annotate  ：图块嵌入 · bulk RNA-seq / marker 基因句子嵌入 ──► 余弦相似度图
  Decompose ：图块/spot 嵌入 + scRNA-seq 嵌入 ──► Tangram 优化 ──► 细胞类型比例
  Retrieve  ：图像查询 ──► ST-bank 中最相似的转录组
  PredEx    ：表达 = 参考 ST spot 表达的相似度加权和
```

### 3.2 ST-bank 与基因句子

ST-bank 收集了带高分辨率 H&E 图像的 Visium 样本，覆盖健康组织、癌症、心衰、阿尔茨海默病等状态。Ensembl ID 统一转成基因符号，去除管家基因，每个 spot 取表达最高的 50 个基因组成句子。稳健性测试中，对图像加高斯噪声、对 UMI 做下采样（高/中/低深度组分别约 11,792、4,512、615 UMI），配对嵌入的相似度比 PLIP 和 OpenAI CLIP 更稳定。

### 3.3 Loki 各模块

- **Align**：用 OmiCLIP 嵌入每个 spot 或图块，再用改造过的 coherent point drift（CPD）配准两团点云，允许非刚性形变且保持拓扑。默认先在目标切片的图块–句子对上微调 10 个 epoch。
- **Annotate**：把 bulk RNA-seq 或 marker 基因列表（如肿瘤用 "TP53 EPCAM KRAS … DSP"）编码成句子，按余弦相似度给每个图块打分；零样本分类时取分数最高的类别。还可以把相似度做 min–max 归一化后与 PLIP 自然语言提示的分数相加。
- **Decompose**：在 Tangram 的优化中用 OmiCLIP 嵌入代替基因表达，从而以 scRNA-seq 为参考，对 Visium spot 或纯 H&E 图块做细胞类型分解；另加一个类似非极大值抑制的步骤让空间概率图更清晰。建议微调 5 个 epoch。
- **Retrieve**：给定图像，返回 ST-bank 中最相似的转录组。
- **PredEx**：图块的表达等于参考 spot 表达的加权和，权重来自图像–转录组相似度，不需要训练回归头。

### 3.4 训练方式

按 CoCa 设置初始化，用对称对比损失训练 20 个 epoch，局部 batch size 64，单张 80 GB A100。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 嵌入质量 | 95 个带注释的 ST-bank 样本及其余样本的 Leiden 聚类，Calinski–Harabasz 分数 | 对比训练后两个编码器的 CH 分数都显著上升；图像嵌入在该指标上优于 UNI 和 GigaPath |
| 组织对齐 | 8 张相邻小肠切片 | 中位 PCC：image-to-ST 0.67–0.80，ST-to-ST 0.62–0.83；PASTE −0.25 至 0.39，GPSA 0.27–0.56；用 PCA 嵌入做 CPD 显著更差 |
| 组织对齐 | 2 张卵巢癌肉瘤切片 | 中位 PCC：ST-to-ST 0.88，image-to-ST 0.86；PASTE 0.26、GPSA 0.43、CAST 0.71 |
| 对齐消融 | 卵巢癌肉瘤 | 预训练+微调 PCC 0.86，仅预训练 0.85，从头训练 0.53 |
| marker 基因零样本注释 | CRC7K、WSSS4LUAD、LC25000、PatchCamelyon | 加权 F1 0.59–0.96，OpenAI CLIP 为 0.03–0.34；PLIP 0.5–0.93；Loki + PLIP 在四个数据集上都最好 |
| 细胞类型分解 | 自有 TNBC 样本，以 Xenium 为真值，12 种方法 | Loki ST 模式和图像模式排第一、第二（impact score 1.32、1.11），Tangram、CARD、Cell2location、RCTD 等为 0.87 至 −1.82；换成 scGPT/scFoundation/Geneformer 嵌入分别排第 6/8/9 |
| 图像→转录组检索 | 预留 ST 样本，Recall@5%/10% | 如脑 0.125/0.227，测试集 0.117/0.208，约为 OpenAI CLIP 和 PLIP 的 2–3 倍 |
| 表达预测 | 39 个正常心脏样本，前 300 个基因 | MSE 在 28/39 个样本最好，PCC 在 16/39 个样本最好（对比 Hist2ST、HisToGene、BLEEP、mclSTExp） |

最值得记住的是：marker 基因句子可以直接作为病理图像的零样本类别提示，而且与自然语言提示互补。在 CRC7K 上 PLIP 把 63% 的肿瘤上皮误判为间质，两者结合后召回率达到 93%。需要打折扣的地方：部分基线并不适合该场景（OpenAI CLIP 不是病理模型）；对齐和分解的大多数结果都在目标切片上做了微调；检索没有真值转录组，只能用检索结果配对图像与查询图像的相似度来评价；把图像嵌入和转录组嵌入取平均用于对齐，并没有超过单一模态。

## 5. 相关工作

- **[GenePT](genept.md)** 与 **[Cell2Sentence](cell2sentence.md)**：OmiCLIP 文本编码器所用的"把表达写成排序基因符号文本"的表示方式即来源于此。
- **[Geneformer](geneformer.md)**、**[scGPT](scgpt.md)**、**[scFoundation](scfoundation.md)**：纯表达基础模型，在 Loki Decompose 中被当作可替换的嵌入基线，排名低于 OmiCLIP。
- **[STPath](stpath.md)**：之后的组织学到 ST 模型，走生成式路线（为每个 spot 预测上万个基因的表达），正好回应了本文自述的"不是生成模型"这一局限。
- **[PLIP](https://doi.org/10.1038/s41591-023-02504-3) / [CONCH](https://doi.org/10.1038/s41591-024-02856-4)**：图像–文字描述的对比模型；OmiCLIP 把文字换成转录组，并证明与 PLIP 互补。

## 6. 局限与思考

- 对比模型不是生成模型：PredEx 和 Retrieve 只能返回参考转录组的组合，无法生成新的表达谱。
- 基因句子只保留前 50 个基因且丢弃了表达量，低表达但重要的基因（如很多转录因子）对文本编码器不可见。
- 只在 spot 层面（Visium 55 µm）建模，单细胞分辨率只能用 Xenium 或 Visium HD 生成的伪 spot 近似。
- 许多主要结果依赖在目标切片上微调，难以分清多少来自预训练（不过卵巢对齐消融显示仅预训练也接近）。
- 训练数据规模相比通用 CLIP 很小，罕见病症覆盖不足，论文自己也把这点列为主要局限。
- 编码器用什么权重初始化，正文只说"按 CoCa 设置"，没有说明是否使用了通用领域的 CoCa 预训练权重。
