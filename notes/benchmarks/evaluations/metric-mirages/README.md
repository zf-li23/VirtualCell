---
id: metric-mirages
title: Metric Mirages in Cell Embeddings
status: done
filled: 2026-05-27
paper: https://www.nature.com/articles/s41587-025-02576-3
code_url: https://github.com/Genentech/Islander
upstream: false
---
# Metric Mirages in Cell Embeddings 学习笔记

> Metric Mirages 是一项对单细胞嵌入评估指标的系统性批判研究。作者提出了一种"漂移群岛"（drifting islands）框架，通过构造已知最优嵌入的合成数据，揭示了广泛使用的单细胞评估指标（如批次校正指标、细胞类型分离指标等）存在严重偏差——许多指标在明显不合理的嵌入上给出高分。该工作为单细胞分析方法评估建立了更可靠的标准。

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
| **论文** | [Metric Mirages in Cell Embeddings](https://www.nature.com/articles/s41587-025-02576-3) |
| **发布日期** | 2025 |
| **出版** | Nature Biotechnology |
| **架构** | 漂移群岛合成框架 + 指标评估 |
| **预训练任务** | 单细胞嵌入评估指标校验 |
| **输入** | 合成 scRNA-seq 数据 |
| **输出** | 评估指标可靠性分析 |
| **词表** |  |
| **参数规模** |  |
| **预训练数据** | 合成数据（漂移群岛） |
| **代码** | [GitHub](https://github.com/Genentech/Islander) |
| **许可** |  |

### 核心思想

> Metric Mirages 是一项对单细胞嵌入评估指标的系统性批判研究。作者提出了一种"漂移群岛"（drifting islands）框架，通过构造已知最优嵌入的合成数据，揭示了广泛使用的单细胞评估指标（如批次校正指标、细胞类型分离指标等）存在严重偏差——许多指标在明显不合理的嵌入上给出高分。该工作为单细胞分析方法评估建立了更可靠的标准。

---

## 2. 模型架构

### 2.1 漂移群岛框架

作者构造了已知最优嵌入的合成数据——漂移群岛：细胞群体在嵌入空间中形成分离良好的"岛屿"。通过系统地引入不同类型的退化（漂移），可以验证评估指标是否能正确识别最优嵌入。

### 2.2 两个核心仓库

- **Islander**: 官方实现，生成合成数据和评估指标。([GitHub](https://github.com/wanghanchen/Islander))
- **scib-metrics** (YosefLab): 标准的单细胞集成评估指标库。([GitHub](https://github.com/YosefLab/scib-metrics))

## 3. 核心创新

### 3.1 指标失败案例

| 指标类型 | 常见指标 | 失败表现 |
|---------|---------|---------|
| 批次校正 | kBET, iLISI | 对明显过度校正给出高分 |
| 生物保存 | NMI, ARI | 聚类性能与嵌入质量脱钩 |
| kNN 指标 | ASW, cLISI | 对退化嵌入不敏感 |

### 3.2 启示

- 现有指标系统存在系统性偏差
- 需要更严格的评估框架
- 合成数据验证应是标准做法

## 4. 数据预处理



## 5. Tokenization 与输入编码



## 6. 预训练



## 7. 下游任务



## 8. 代码结构速览



## 9. 关键概念 Q&A



## 10. 延伸阅读

- [scib-metrics 文档](https://scib-metrics.readthedocs.io)
- [scIB 原始论文](https://www.nature.com/articles/s41587-021-01033-z)
