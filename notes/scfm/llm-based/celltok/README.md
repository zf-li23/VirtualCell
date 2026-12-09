---
id: celltok
title: CellTok
status: done
filled: 2026-05-28
paper: https://www.biorxiv.org/content/10.1101/2025.10.22.684047v1
code_url: https://github.com/sunnsset/CellTok
---
# CellTok 学习笔记

> CellTok 是一个早融合（early-fusion）多模态大语言模型，专为单细胞转录组学设计。通过基于 token 的细胞统一表示，支持细胞级别任务、群体级别任务和交互式问答。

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
| **论文** | [CellTok](https://www.biorxiv.org/content/10.1101/2025.10.22.684047v1) |
| **发布日期** | 2025 |
| **出版** | bioRxiv |
| **架构** | 早融合多模态 LLM |
| **预训练任务** | 多模态细胞理解 |
| **输入** | scRNA-seq + 文本查询 |
| **输出** | 细胞嵌入 / 问答响应 |
| **词表** |  |
| **参数规模** |  |
| **预训练数据** | scRNA-seq 数据 |
| **代码** | [GitHub](https://github.com/sunnsset/CellTok) |
| **许可** |  |

### 核心思想

> CellTok 是一个早融合（early-fusion）多模态大语言模型，专为单细胞转录组学设计。通过基于 token 的细胞统一表示，支持细胞级别任务、群体级别任务和交互式问答。

---

## 2. 模型架构

### 2.1 早融合策略

在模型早期就将基因表达 token 和文本 token 融合，而非后期对齐。

### 2.2 统一 Token 表示

细胞被编码为一系列 token，可以与自然语言 token 进行交互。

## 3. 核心创新

### 3.1 早融合多模态

不同于 Geneformer/scGPT 等纯表达模型，CellTok 直接从输入端融合表达和文本。

### 3.2 交互式问答

支持自然语言与细胞数据的交互查询。

## 4. 数据预处理



## 5. Tokenization 与输入编码



## 6. 预训练



## 7. 下游任务



## 8. 代码结构速览



## 9. 关键概念 Q&A



## 10. 延伸阅读

- [代码](https://github.com/sunnsset/CellTok)
