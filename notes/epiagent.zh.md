# EpiAgent

> 面向 scATAC-seq 的基础模型：把每个细胞的可及 cCRE 按 TF-IDF 排序组成"细胞句子"，用细胞–cCRE 对齐任务和信号重建在约 500 万个细胞上预训练一个双向 Transformer，再用同一个主干完成特征提取、注释、插补、整合、扰动预测和 in silico cCRE 敲除。

| 速览 | |
|---|---|
| 架构 | 嵌入模块（约 6.98 亿参数）+ 18 层双向 Transformer encoder（512 维、8 头、FlashAttention v2；约 5,700 万）+ 单层信号解码器（约 6.95 亿）；总计约 14 亿参数 |
| 输入 | 细胞句子：[CLS]、该细胞可及 cCRE 在 1,355,445 个人类 cCRE 固定词表中的索引（按 TF-IDF 值排序）、[SEP]；cCRE 嵌入 + rank 嵌入；最长 8,192 个 token |
| 训练目标 | 细胞–cCRE 对齐（CCA）和信号重建（SR）；前两个 epoch 额外用 replaced language modeling（RLM）做预热 |
| 参数量 | 共约 14 亿（嵌入模块约 6.98 亿、encoder 约 5,700 万、信号解码器约 6.95 亿） |
| 训练数据 | Human-scATAC-Corpus：约 500 万个细胞、超过 350 亿个 token、31 种组织（27 个整理的数据集加 30 个 10x PBMC 样本）；预训练 12 个 epoch |

## 1. 问题与动机

scATAC-seq 的候选顺式调控元件（cCRE）数量巨大，数据极度稀疏，取值近似二值。作者指出现有方法的四个不足：大多只针对单一任务；没有利用大规模数据中的细胞异质性，每遇到新数据都要重新训练；以细胞 × cCRE 矩阵为输入，必须先做过滤，丢掉了很多可及的 cCRE；而且一些关键问题，比如预测细胞对刺激或遗传扰动的响应、模拟 cCRE 敲除后的状态变化，还没有人解决。

转录组基础模型（Geneformer、scGPT、scFoundation、GeneCompass）提供了思路，但直接照搬有两个障碍：每个细胞只有少量 cCRE 可及，且取值近乎二值，很难构造细胞句子；cCRE 之间没有天然顺序，掩码或生成式语言建模不太适用。

## 2. 核心思路

- **基于统一 cCRE 词表的细胞句子。** 所有数据都映射到同一套固定的 cCRE 上，各数据集因此共享词表。每个细胞只保留可及的 cCRE，按 TF-IDF 排序，让在语料中少见的 cCRE 排在前面。百万维的稀疏向量变成一条较短的索引序列，也不需要做特征过滤。这对应 Geneformer 的 rank value encoding，只是把中位数归一化的表达换成了 TF-IDF。
- **适合二值、无序 token 的预训练任务。** 作者认为掩码语言模型不合适：cCRE 是否可及比它的具体分数更重要，而在 136 万个 cCRE 上做 softmax 收敛慢、容易崩溃。于是改用 CCA：根据细胞嵌入判断某个 cCRE 在该细胞中是否可及；以及 SR：从细胞嵌入重建完整的二值可及性谱。两者都把 [CLS] 嵌入直接绑定到可及性上，双向注意力则学习共可及关系，作者把它解读为染色质层面的调控网络。
- **条件以嵌入形式叠加。** 把扰动 token、由 GNN 得到的基因扰动嵌入或批次 token 加到 [CLS] 的输入嵌入上，同一个主干就能预测扰动后的状态，或生成去批次的嵌入。由于细胞只是一组索引，敲除某个 cCRE 就是删掉一个 token。

## 3. 方法

### 3.1 整体流程

```text
fragments / peak 矩阵 ──映射到固定 cCRE 集合（1,355,445 个）──> 细胞 × cCRE 计数
        │ 在 Human-scATAC-Corpus 上做 TF-IDF；保留非零 cCRE；降序排序
        ▼
细胞句子：[CLS] c_1 c_2 ... c_M [SEP]     （M ≤ 8,190，超长则随机抽样）
        │ cCRE 嵌入（512 维）+ rank 嵌入（512 维）  （可在 [CLS] 上叠加条件嵌入）
        ▼
EpiAgent transformer：18 个双向 encoder block，8 头
        │
   ├─ 上下文 cCRE 嵌入 ──> RLM 判别器（仅预热阶段）
   ├─ [CLS] = 细胞嵌入 ⊕ 输入 cCRE 嵌入 ──> CCA 二分类器
   └─ [CLS] ──> 信号解码器（一层线性）──> 全部 cCRE 的可及性
```

### 3.2 语料与 tokenization

在无标签语料上统一做 peak calling 会让 cCRE 偏向细胞数多的类型，因此作者没有这样做，而是合并了三个图谱已发表的 cCRE 集合（不含大脑的成人多组织图谱、成人大脑图谱、血液与骨髓数据），把重叠区间合并，并去掉在少于 100 个细胞中可及的 cCRE。可及 cCRE 少于 100 个的细胞被过滤。TF-IDF 不改变哪些位置为零，所以 tokenization 恰好保留可及的 cCRE，并按变换后的值排序。最大长度 8,192 是计算成本和覆盖度之间的折中：超长的细胞在每次前向时随机抽样，补充材料中有对这一选择的分析。

### 3.3 预训练

- **CCA：** 对一个有 M 个可及 cCRE 的细胞，不放回地抽取 min(α·M, P−M) 个不可及 cCRE。把细胞嵌入分别与每个可及和被抽中的 cCRE 的输入嵌入（未经过注意力）拼接，用加权 BCE（pos_weight = α）判断是否可及。α 随训练增大：12 个 epoch 中每四个 epoch 依次取 1、2、5。直接使用嵌入表还能让庞大的 cCRE 嵌入模块得到训练，加快收敛。
- **SR：** 把细胞嵌入解码为全部 cCRE 上的二值可及性向量，用 BCE（pos_weight = 100）。用分类而非回归，收敛更快，语料也只需存 cCRE 索引；补充分析同样显示分类优于拟合 TF-IDF 值。
- **RLM：** 只用 CCA 和 SR 时，训练初期有时会崩溃，因此在前两个 epoch 中，把每个句子 50% 的 token 替换为不可及的 cCRE，由判别器在每个上下文嵌入上判断该 token 是否真的可及（类似 ELECTRA）。

### 3.4 下游适配

- **无监督特征提取：** 在新数据上继续做 CCA + SR，α 固定为 1；也可以直接用零样本嵌入。
- **监督注释：** [CLS] 嵌入接三层 MLP（隐藏层 256、128），用 focal loss 照顾稀有类型。
- **插补：** 信号解码器从细胞嵌入重建细胞 × cCRE 矩阵。
- **扰动响应：** 在未扰动细胞的 [CLS] 输入上加一个可学习的 [PER] 嵌入（单一刺激），或加一个基因扰动嵌入（遗传扰动；由 Gene Ontology 图上的 GNN 得到，因此未见过的基因也有嵌入），再解码出扰动后的谱。
- **整合与映射：** 在 [CLS] 上加批次嵌入，得到去批次的参考嵌入；查询细胞通过 mutual nearest neighbours 映射到参考上，用 20 个最近参考邻居的标签做标签迁移。
- **In silico cCRE 敲除：** 在细胞句子中删除（或先插入再删除）某个 cCRE 索引，观察细胞嵌入的变化。
- **EpiAgent-B / EpiAgent-NT：** 把信号解码器换成 MLP 分类器，分别在大脑图谱（Li2023a）和多组织图谱（Zhang2021）上训练，之后直接用于新数据集，不再训练。

## 4. 实验与结论

基准使用四个未参与预训练的数据集：Kanemaru2023（心脏）和 Li2023b（大脑）与语料相近；Buenrostro2018（造血）和 Ameen2022（体外干细胞）则与语料差别较大。

| 任务 | 设置 | 主要结果 |
|---|---|---|
| 无监督特征提取 | 对比 cisTopic、SCALE、PeakVI、SCALEX、scBasset、CASTLE；Leiden 聚类，NMI / ARI | 微调后的 EpiAgent 在四个数据集上均最佳；零样本在与语料相近的数据上也有竞争力，尤其是大脑；在 Buenrostro2018 上 scBasset 第二；嵌入能还原造血轨迹和伪时间 |
| 数据集内注释 | 2/3 作参考，1/3 作查询；对比 PCA+SVM、MLP、EpiAnno、Cellcano、SANGO | 各数据集上均最佳；accuracy 平均比 Cellcano 高 11.0%，macro F1 平均比 SANGO 高 21.5% |
| 跨数据集注释 | 大脑参考 Li2023a / Lee2023（都在预训练语料中）→ 查询 Li2023b | 始终最佳；以 Li2023a 为参考时，只有 EpiAgent 和 Cellcano 能较好地识别抑制性神经元 |
| 插补 | 对比 scCASE、scOpen 和原始数据 | 插补后聚类的 NMI 平均比原始数据高 11.1%，ARI 高 18.6%；与同类细胞平均谱的相关性最高（中位数 > 0.8），在 cCRE 和细胞两个层面与原始数据的相关性也最高 |
| 刺激响应 | LPS 刺激的骨髓细胞（dsciATAC-seq），每次留出一种细胞类型；对比 scGen、scPRAM 和均值偏移基线 | 在前 1,000 个差异可及 cCRE 上，平均可及性变化的 R² > 0.7；对变化最大的前 100 个上调/下调 cCRE，方向预测准确率 > 90%；Wasserstein 距离最低 |
| 未见过的遗传扰动 | CRISPR-sciATAC（GM12878、K562、MCF7）和 Spear-ATAC（K562）；留出 25% 的扰动；对比 GEARS | 在 Pierce2021 上 Pearson 相关比 GEARS 高 24.2%；GEARS 在 Liscovitch-Brauer2021 上失效，方向预测接近随机 |
| 整合与映射 | 用三个数据集构建大脑参考；对比零样本 EpiAgent、PCA 和特征提取基线 | NMI、ARI、kBET、iLISI 综合最佳；10x multiome 查询细胞的迁移标签与 marker 基因表达一致，包括稀有的内皮细胞 |
| In silico cCRE 敲除 | 启动子敲除与 Spear-ATAC CRISPR 细胞对比；ccRCC 嵌合细胞 | 对多数基因，敲除后的细胞在嵌入空间中更接近 CRISPR 编辑细胞（单侧 t 检验 P < 0.05）；删除 EGLN3、ABCC1、VEGFA 的启动子使细胞向癌细胞来源成分更低的方向移动，ccRCC 特异的 EGLN3 和三者联合敲除效果最强 |
| 新数据集注释 | EpiAgent-B 用于 Li2023b，EpiAgent-NT 用于 Kanemaru2023 | accuracy 分别 > 0.88 和 > 0.95；balanced accuracy 和 macro F1 均 > 0.8 |

最值得记住的是：只要把预训练目标从 token 预测改成细胞–cCRE 对齐和信号重建，细胞句子的思路就能迁移到染色质数据上；而且一个主干可以覆盖整个 scATAC 分析流程，包括此前没有专门 scATAC 方法的扰动预测。需要打折扣的地方：扰动任务的基线是为 scRNA-seq 设计的（scGen、scPRAM、GEARS）；遗传扰动测试集很小（每个细胞系 5–19 个扰动）；跨数据集注释的参考数据在预训练语料中；ccRCC 敲除分析用的是合成的嵌合细胞，作者也强调结论不代表因果关系。

## 5. 相关工作

- **[Geneformer](geneformer.md)**：最直接的模板。EpiAgent 把可及 cCRE 排序组成的细胞句子，是 Geneformer rank value encoding 在染色质上的对应物，但把掩码 token 预测换成了 CCA 和信号重建。
- **[scGPT](scgpt.md)**：用附加的条件 token 和批次 token 处理扰动与整合，这一做法来自转录组基础模型；scGPT 也是 ccRCC 案例中的对比方法。
- **[GET](get.md)**：在 pseudobulk、区域层面结合 motif 特征的可及性模型，目标是表达预测和调控推断。作者把它作为今后利用 EpiAgent 上下文 cCRE 嵌入的参考，而 EpiAgent 本身面向细胞层面的任务。
- **[ChromFound](chromfound.md)、[EpiFoundation](epifoundation.md)、[Atacformer](atacformer.md)**：同期的 scATAC 基础模型，对 peak 的 token 化方式各不相同；EpiAgent 选择固定的通用 cCRE 词表，每个 cCRE 一个可学习嵌入。

## 6. 局限与思考

- 约 96% 的参数集中在 cCRE 嵌入表和信号解码器上，两者都绑定于固定的人类 cCRE 集合：集合之外的区域无法表示，其他物种也用不了。作者提出加入 DNA 序列，让不同物种共享 cCRE 嵌入。
- token 只携带可及性和排名；超过二值的计数信息只剩下 TF-IDF 顺序，可及 cCRE 超过 8,190 个的细胞在每次前向时被随机抽样。
- 预训练配方需要小心调：作者用 RLM 预热来避免崩溃，CCA 用分阶段的 α。模型对这些选择有多敏感，放在补充材料而不是正文里。
- 所谓"零样本"注释模型其实是分别在一个大脑图谱和一个多组织图谱上训练的监督分类器，只能输出这些图谱中已有的细胞类型。
- 上下文 cCRE 嵌入没有用于调控网络分析或基因表达预测，作者把两者列为未来工作；因此"注意力捕获了调控网络"这一说法并没有被直接检验。
- 若干分析（任务消融、最大长度、VAE 与 Transformer 预训练的比较）只出现在补充说明中，正文各用一句话概括。
