#!/usr/bin/env python3
"""
new_note.py — 为上游清单中的一篇论文创建笔记，自动放到对应分类目录。

用法:
  # 1) 按关键词在上游清单中搜索，创建空白笔记（基于 notes/_template.md）
  python scripts/new_note.py scGPT
  python scripts/new_note.py "virtual cell" --list       # 列出所有标题含关键词的论文
  python scripts/new_note.py "virtual cell" --list --pick 3
  python scripts/new_note.py Tabula --id tabula          # 自定义笔记 id（目录名）

  # 2) 从结构化 JSON 生成完整笔记（字段见 --example）
  python scripts/new_note.py --json data/scgpt.json

  # 3) 上游未收录的论文：手动指定分类
  python scripts/new_note.py --json data/x.json --section benchmarks/evaluations

完成后会自动运行 scripts/sync.py 更新前端数据。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import vclib
from vclib import NOTES_DIR, ROOT, TEMPLATE_FILE, TEMPLATE_MARKERS, norm_url

EXAMPLE = {
    "id": "scgpt",
    "title": "scGPT",
    "paper_url": "https://www.nature.com/articles/s41592-024-02201-0",
    "code_url": "https://github.com/bowang-lab/scGPT",
    "year": "2024",
    "venue": "Nature Methods",
    "summary": "一句话描述这个模型的核心思想。",
    "arch": "GPT (Causal Transformer)",
    "task": "生成式预训练 / MLM",
    "input": "基因 token + 表达值",
    "output": "基因表达预测 / 细胞嵌入",
    "vocab": "~30K 基因",
    "params": "~50M",
    "data": "33M+ 细胞",
    "license": "MIT",
    "architecture": "### 2.1 整体架构\n\n...",
    "innovation": "### 3.1 核心创新\n\n...",
    "preprocessing": "### 4.1 Pipeline\n\n...",
    "tokenization": "### 5.1 基因编码\n\n...",
    "pretrain": "### 6.1 预训练数据\n\n...",
    "downstream": "| 任务 | 方法 | 性能 |\n|---|---|---|",
    "code_structure": "```\nproject/\n└── model.py\n```",
    "qa": "**Q: ...？**\n\nA: ...",
    "references": "- [论文](url)\n- [代码](url)",
}

TEMPLATE = """\
---
id: {id}
title: {title}
status: done
filled: {date}
paper: {paper_url}
code_url: {code_url}
---

# {title} 学习笔记

> {summary}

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
| **论文** | [{title}]({paper_url}) |
| **发布日期** | {year} |
| **出版** | {venue} |
| **架构** | {arch} |
| **预训练任务** | {task} |
| **输入** | {input} |
| **输出** | {output} |
| **词表** | {vocab} |
| **参数规模** | {params} |
| **预训练数据** | {data} |
| **代码** | [GitHub]({code_url}) |
| **许可** | {license} |

### 核心思想

> {summary}

---

## 2. 模型架构

{architecture}

## 3. 核心创新

{innovation}

## 4. 数据预处理

{preprocessing}

## 5. Tokenization 与输入编码

{tokenization}

## 6. 预训练

{pretrain}

## 7. 下游任务

{downstream}

## 8. 代码结构速览

{code_structure}

## 9. 关键概念 Q&A

{qa}

## 10. 延伸阅读

{references}
"""


def search(entries: list[vclib.Entry], query: str, list_all: bool = False) -> list[vclib.Entry]:
    """模型名（冒号前）完全一致时直接命中；否则按标题子串匹配。"""
    q = query.lower()
    exact = [e for e in entries if e.short.lower() == q]
    if exact and not list_all:
        return exact
    return [e for e in entries if q in e.title.lower()]


def choose(entries, query, pick, list_all=False) -> vclib.Entry:
    hits = search(entries, query, list_all)
    if not hits:
        sys.exit(f"❌ 上游清单中没有包含 “{query}” 的论文。上游未收录的论文请用 --json + --section。")
    if (len(hits) > 1 or list_all) and pick is None:
        print(f"找到 {len(hits)} 篇，请用 --pick N 选择：")
        for i, e in enumerate(hits, 1):
            print(f"  {i:>2}. [{e.year} {e.venue}] {e.title[:90]}  ({e.section})")
        sys.exit(2)
    idx = (pick or 1) - 1
    if not 0 <= idx < len(hits):
        sys.exit(f"❌ --pick 超出范围 1..{len(hits)}")
    return hits[idx]


def fill(data: dict) -> str:
    keys = ["paper_url", "code_url", "summary", "arch", "task", "input", "output", "vocab",
            "params", "data", "license", "architecture", "innovation", "preprocessing",
            "tokenization", "pretrain", "downstream", "code_structure", "qa", "references"]
    merged = {k: "" for k in keys} | data | {"date": date.today().isoformat()}
    return TEMPLATE.format(**merged)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?", help="在上游清单标题中搜索的关键词")
    ap.add_argument("--json", type=Path, help="结构化 JSON，生成完整笔记")
    ap.add_argument("--pick", type=int, help="搜索结果有多个时选择第 N 个")
    ap.add_argument("--list", action="store_true", help="列出所有标题包含关键词的论文（不只模型名精确匹配）")
    ap.add_argument("--id", help="笔记 id（目录名），默认取模型名")
    ap.add_argument("--section", help="上游未收录时手动指定分类，如 benchmarks/evaluations")
    ap.add_argument("--example", action="store_true", help="打印 JSON 字段示例")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的笔记")
    a = ap.parse_args()

    if a.example:
        print(json.dumps(EXAMPLE, ensure_ascii=False, indent=2))
        return
    if not a.query and not a.json:
        ap.print_help()
        sys.exit(1)

    entries = vclib.parse_upstream()
    data = json.loads(a.json.read_text(encoding="utf-8")) if a.json else {}

    # 定位上游条目：优先 JSON 中的 paper_url，其次关键词
    entry = None
    if data.get("paper_url"):
        u = norm_url(data["paper_url"])
        entry = next((e for e in entries if any(norm_url(x) == u for x in e.links.values())), None)
    if entry is None and (a.query or (not a.section and data.get("title"))):
        entry = choose(entries, a.query or data["title"], a.pick, a.list)

    if entry is None and not a.section:
        sys.exit("❌ 未在上游找到该论文；如确认上游未收录，请用 --section 指定分类。")
    section = entry.section if entry else a.section
    if section not in vclib.section_paths():
        sys.exit(f"❌ 无效分类 {section}，可选：{sorted(vclib.section_paths())}")

    title = data.get("title") or (entry.short if entry and entry.short else (entry.title if entry else ""))
    nid = a.id or data.get("id") or vclib.slugify(title)
    dest = NOTES_DIR / section / nid / "README.md"
    taken = [p for p in NOTES_DIR.glob(f"**/{nid}/README.md") if p != dest]
    if taken:
        sys.exit(f"❌ 笔记 id “{nid}” 已被 {taken[0].relative_to(ROOT)} 使用，请用 --id 换一个")
    if dest.exists() and not a.force:
        sys.exit(f"❌ {dest.relative_to(ROOT)} 已存在（--force 覆盖）")

    if entry:
        data.setdefault("paper_url", entry.url)
        data.setdefault("year", entry.year)
        data.setdefault("venue", entry.venue)
    data["id"], data["title"] = nid, title

    if a.json:
        content = fill(data)
    else:
        fm, body = vclib.parse_frontmatter(TEMPLATE_FILE.read_text(encoding="utf-8"))
        body = body.replace("[模型名称]", title)
        if entry:
            body = body.replace("[标题](链接)", f"[{entry.title}]({entry.url})")
            body = body.replace("| YYYY-MM |", f"| {entry.year} |").replace("| 期刊/会议 |", f"| {entry.venue} |")
        content = vclib.dump_frontmatter(
            {"id": nid, "title": title, "status": "draft", "paper": data.get("paper_url", "")}, body)
    if entry is None:
        content = content.replace("\n---\n", "\nupstream: false\n---\n", 1)

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    print(f"✅ 写入 {dest.relative_to(ROOT)}")
    if entry:
        print(f"   上游: [{entry.year} {entry.venue}] {entry.title}")

    if a.json:
        left = [m for m in TEMPLATE_MARKERS if m in content]
        if left:
            print(f"⚠️ 模板残留: {left}")

    subprocess.run([sys.executable, str(ROOT / "scripts" / "sync.py")], check=False)


if __name__ == "__main__":
    main()
