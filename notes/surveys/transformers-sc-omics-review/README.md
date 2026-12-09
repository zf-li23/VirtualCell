---
id: transformers-sc-omics-review
title: Transformers in Single-Cell Omics: A Review and New Perspectives
status: done
filled: 2026-05-28
paper: https://www.nature.com/articles/s41592-024-02353-z
---
# Transformers in Single-Cell Omics: A Review and New Perspectives 学习笔记

> 由 Fabian Theis 团队撰写的综合性综述，系统回顾了 Transformer 架构在单细胞组学中的应用。首先介绍 Transformer 架构及其单细胞适配方案，然后全面综述现有应用，并批判性地讨论未来潜力。研究了 Transformer 在单细胞数据中面临的无序性挑战、计算效率问题等局限性，为机器学习与单细胞生物学的交叉领域提供了结构化展望。

---

## 📋 目录

1. [模型概述](#1-模型概述)
2. [模型架构](#2-模型架构)
3. [核心创新](#3-核心创新)
4. [数据预处理](#4-数据预处理)
5. [Tokenization 与输入编码](#5-tokenization-与输入编码)
6. [预训练](#6-预训练)
7. [下游任务](#7-下游任务)
8. [代码结构速览](#8-代码结构速览)
9. [关键概念 Q&A](#9-关键概念-qa)
10. [延伸阅读](#10-延伸阅读)

---

## 1. 模型概述

| 属性 | 描述 |
|------|------|
| **论文** | [Transformers in Single-Cell Omics: A Review and New Perspectives](https://www.nature.com/articles/s41592-024-02353-z) |
| **发布日期** | 2024 |
| **出版** | Nature Methods |
| **架构** | Transformer 架构综述 |
| **预训练任务** | 单细胞组学 Transformer 应用综述 |
| **输入** |  |
| **输出** |  |
| **词表** |  |
| **参数规模** |  |
| **预训练数据** |  |
| **代码** | [GitHub]() |
| **许可** |  |

### 核心思想

> 由 Fabian Theis 团队撰写的综合性综述，系统回顾了 Transformer 架构在单细胞组学中的应用。首先介绍 Transformer 架构及其单细胞适配方案，然后全面综述现有应用，并批判性地讨论未来潜力。研究了 Transformer 在单细胞数据中面临的无序性挑战、计算效率问题等局限性，为机器学习与单细胞生物学的交叉领域提供了结构化展望。

---

## 2. 模型架构

### 2.1 Transformer 架构基础

论文首先回顾了 Transformer 的核心组件：
- **自注意力机制**: 建模输入序列中所有位置之间的关系
- **多头注意力**: 并行学习不同的关系模式
- **位置编码**: 为无序的基因表达数据提供位置信息
- **前馈网络**: 非线性变换层

### 2.2 单细胞适配策略

由于 scRNA-seq 数据缺乏天然的序列顺序，主要的适配策略包括：
- **基因级编码**: 将每个基因视为一个 token（如 scGPT, Geneformer）
- **表达值编码**: 将表达离散化为分箱 token
- **Pair 编码**: (基因, 表达值) 联合编码

## 3. 核心创新

### 3.1 全面涵盖的模型

| 模型 | 架构特点 | 预训练策略 |
|------|---------|----------|
| scBERT | 基于 BERT | 掩码基因预测 |
| Geneformer | 基于 BERT | 基因排名编码 |
| scGPT | 基于 GPT | 生成式预训练 |
| scFoundation | 基于 Transformer | xTrimo 架构 |
| CellPLM | 图+Transformer | 细胞间关系 |

### 3.2 关键见解

- Transformer 的泛化能力在单细胞领域具有巨大潜力
- 数据无序性是需要解决的核心挑战
- 当前的评估标准需要更严格的基准
- 结合生物学先验知识是重要的未来方向

## 4. 数据预处理

综述讨论了单细胞数据的预处理挑战，包括批次效应校正、数据标准化、高变基因选择等。

## 5. Tokenization 与输入编码

综述深入比较了不同的基因表达编码策略：基因级 token、表达分箱 token、Pair token 等。

## 6. 预训练

综述讨论了自监督预训练策略：掩码建模、对比学习、生成式预训练等。

## 7. 下游任务

综述涵盖的下游任务：
- 细胞类型注释
- 基因调控网络推断
- 扰动响应预测
- 多组学整合
- 空间转录组学

## 8. 代码结构速览



## 9. 关键概念 Q&A



## 10. 延伸阅读

- [论文](https://www.nature.com/articles/s41592-024-02353-z)
- 被引量：该领域被引最多的综述之一
