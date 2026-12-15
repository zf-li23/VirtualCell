# CellTok

> 用 VQ-VAE 把每个细胞压缩成 32 个离散码，把 256 个码本条目加入 Qwen2.5-7B 的词表，在细胞 token 与文本混排的序列上做自回归训练（early fusion）；这样一个模型既能描述和生成细胞，又因为细胞表示很短，可以对多达 100 个细胞的整群细胞进行推理，包括细胞间通讯。

| 速览 | |
|---|---|
| 架构 | VQ-VAE 细胞分词器（带 LayerNorm 和 PReLU 的 MLP 编码器/解码器，256 条码本，32 段、每段 8 维）+ 扩展词表的 Qwen2.5-7B-Instruct，用 LoRA 微调（约 2% 参数） |
| 输入 | 固定 5,000 基因面板上的 log 归一化表达，编码为 `<cell_token_start>` + 32 个码 + `<cell_token_end>`，与文本交替 |
| 训练目标 | 分词器：MSE 重建 + 码本损失与 commitment 损失。LLM：在"细胞→文本"（理解）和"文本→细胞"（生成）配对上做下一个 token 预测，再做任务微调 |
| 参数量 | Qwen2.5-7B-Instruct + LoRA（约 2% 参数）+ VQ-VAE tokenizer（参数量论文未报告） |
| 训练数据 | 6,800 万个 CELLxGENE 细胞（285 种组织、660 种细胞类型），按研究划分为 6,380 万训练 / 470 万测试；LLM 用 500 万个码-文本对与通用语料 1:1 混合；两张 A100 训练 340 小时 |

## 1. 问题与动机

大型细胞模型把每个细胞嵌入成很长的连续向量，难以与 LLM 中的知识和推理能力结合；而且逐个细胞处理，很难刻画细胞群体内部的相互作用。基于 LLM 的方法也各有问题：CellWhisperer 的 CLIP 匹配无法生成；Cell2Sentence 的排序基因名丢失了定量信息；直接给 LLM 喂 marker 基因（GPTCelltype）能力有限；而且这些方法中一个细胞都要占用很多 token，大群体塞不进上下文。

## 2. 核心思路

像 early-fusion 多模态 LLM（Chameleon 式）对待图像那样对待细胞：先学一个离散分词器，再把这些 token 并入 LLM 词表，让模型像读写单词一样读写它们。采用乘积量化式的 VQ-VAE，把隐变量切成 32 段，每段替换为共享的 256 条码本中最近的码，于是每个细胞是 32 个 token 的"单词"，而且仍能较好地重建表达谱。细胞表示短是群体级任务的关键：100 个细胞约 3,400 个 token，LLM 可以在整群细胞上做注意力，回答其组成、疾病状态或信号通讯等问题。

## 3. 方法

### 3.1 整体流程

```text
细胞表达（5,000 基因，log 归一化）─► 编码器 ─► z（256 维）─ 切成 32 × 8 ─► 256 个码中最近者 ─► 32 个码 id
                                                    └─ 解码器重建 x'（MSE）─┘
Qwen2.5-7B 词表 + <code_0..255>、<cell_token_start/end>
CellTok-base："<cell> c1..c32 </cell>" ─► "This cell is a mature NK T cell from the blood of ..."   （理解）
             "Generate a cell. This cell is an alveolar macrophage ..." ─► "<cell> c1..c32 </cell>" ─► 解码器 ─► 表达  （生成）
任务微调：注释、生成、群体注释、疾病状态、细胞间通讯、问答
```

### 3.2 细胞分词器

所有数据集对齐到共享的 5,000 基因面板并做 log 归一化。编码器输出被切成 32 段、每段 8 维，每段量化为欧氏距离最近的码本向量，拼接后解码。损失沿用 VQ-VAE（重建 MSE、码本损失、按 β 加权的 commitment 损失）。消融显示：在总隐维度固定时，段数越少，隐空间和重建质量都明显变差；码本大小和码向量维度则没有一致趋势；最终选择 256 / 32 / 8。与 scVI、PCA、NMF 相比，离散隐表示的隐空间指标和重建指标相当（细节见附录），不同细胞类型对码的使用也有系统性差异。

### 3.3 LLM 训练与任务变体

GPT-4o 把每个细胞的元数据写成一句描述，得到码-文本配对。CellTok-base 用 LoRA 训练 attention、前馈、token 嵌入和输出投影层，500 万个配对与通用语料 1:1 混合以保留语言能力（batch 64，3 个 epoch）。随后微调出任务变体：按数据集微调的 CellTok-annotation 和 CellTok-generation，以及群体级模型（CellTok-homogeneous、-heterogeneous、-disease、-CCC，以及在多个群体任务上联合训练的 CellTok-mix）。细胞间通讯任务以 CellChat 为每对源-靶细胞类型推断的通路列表作为目标。

## 4. 实验与结论

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 零样本细胞类型注释 | 留出的小肠、脑、血液研究；用 uHAF 对齐标签 | 小肠上 CellTok-base 准确率 0.64，与 Cell2Sentence 持平，高于 CellWhisperer（0.56）和 GPT-4o（0.46）；超过以 GPTCelltype 方式提示的更大 LLM |
| 微调注释 | 每个数据集 10,000 训练 / 1,000 测试细胞 | CellTok-annotation 与 scGPT、Geneformer、TOSICA 相当 |
| 表达生成 | 同样三个研究；SCC、PCC、ED、NMI、AMI | 远好于 Cell2Sentence，与 scDiffusion 相当 |
| 同质群体注释 | 肺部 COVID-19 图谱，供体 ctr53 训练、ctr55 测试；10-20 / 20-50 / 50-100 个细胞一组 | CellTok-mix 准确率 0.90 / 0.93 / 0.98；最好的逐细胞投票基线为 0.90 / 0.90 / 0.93（CellTok-annotation）和 0.87 / 0.90 / 0.91（Cell2Sentence）；单任务 CellTok-homogeneous 只有约 0.80 |
| 异质群体注释 | 每组混合 7 种类型中的两种，包括易混淆的 T 细胞亚群 | CellTok-heterogeneous 0.85 / 0.86 / 0.81，最好的基线 Geneformer 0.66 / 0.68 / 0.65；零样本 CellWhisperer 0.03 到 0.10 |
| 群体内疾病状态 | 健康与 COVID-19 细胞混合成组 | 细胞类型准确率 0.95 到 0.98；疾病召回约 0.68-0.70、精确率约 0.65-0.67（无基线） |
| 细胞间通讯 | CellChat 通路，10 个训练供体、4 个测试供体 | 微调后的 CellTok-CCC 远高于随机和零样本变体，不提供细胞类型时也成立；预测通路与测试供体的真实通路最接近，而非任何训练供体 |
| 主干消融 | Qwen2.5 0.5B / 3B / 7B、LLaMA3-8B，零样本注释 | 主干越大总体越好，分词器在不同模型家族上都有效 |

值得记住的是：紧凑的离散细胞词表把群体级推理变成了普通的长上下文语言建模，这是逐细胞嵌入或基因句子方法在这种规模下做不到的。需要谨慎的地方：群体实验只用了一个肺部数据集，每个划分只有一两个供体；细胞间通讯的"真值"是 CellChat 的输出而非实测通讯；单任务 CellTok-homogeneous 不如简单的逐细胞投票；零样本注释准确率一般（某数据集 0.64）；提取出的主干消融数值并不严格单调。

## 5. 相关工作

- **[Cell2Sentence](cell2sentence.md)**：基因名序列化路线；CellTok 认为它丢失定量信息、每个细胞占用 token 太多而无法做群体任务，并在生成上超过它。
- **[CellWhisperer](cellwhisperer.md)**：CLIP 式匹配加软 token 对话；CellTok 把这种"匹配"范式与让细胞成为一等词表成员的生成范式相对照。
- **[RVQ-Alpha](rvq-alpha.md)**：同样把细胞离散化为码供 LLM 使用，采用残差向量量化，而不是 CellTok 的分段码本。
- **[CellHermes](cellhermes.md)**：另一种接口选择，用文本定义的方式向 LLM 呈现细胞，而不是学习细胞 token。
- **[Chameleon](https://arxiv.org/abs/2405.09818) / [VQ-VAE](https://arxiv.org/abs/1711.00937)**（Chameleon 式 early-fusion 模型与 VQ-VAE）：CellTok 迁移到单细胞数据的视觉-语言方案。

## 6. 局限与思考

- 分词器使用固定的 5,000 基因面板（作者自述），面板外的基因对模型不可见。
- 用 256 个条目中的 32 个码表示一个细胞是很强的压缩；细粒度或稀有状态信息保留了多少，只用总体重建指标评估过。
- LLM 看到的码本身没有含义，码与生物学的所有关联都要从 500 万个配对中学；LLM 的先验知识在细胞理解（而非回答后续文本问题）中究竟用上了多少并不清楚。
- 群体任务只在一个数据集、极少供体上评估，若干任务没有外部基线。
- 生成和主干消融的确切数值在提取的表格中难以辨认，这里只报告论文的定性结论。
