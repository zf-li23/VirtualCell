#!/usr/bin/env python3
"""
new_note.py — 为演化树（scripts/evo_tree.json）上的一个节点创建笔记，自动放到对应分类目录。

本仓库只为上游演化树上的模型写笔记，因此这里按节点名查找（大小写不敏感）。

用法:
  python scripts/new_note.py GenePT                     # 基于 notes/_template.md 创建 draft 笔记
  python scripts/new_note.py GenePT --id genept         # 自定义笔记 id（目录名）
  python scripts/new_note.py --todo                     # 列出还没有笔记的节点
  python scripts/new_note.py --json data/genept.json    # 从结构化 JSON 生成完整笔记（JSON 需含 title=节点名）
  python scripts/new_note.py --example                  # 打印 JSON 字段示例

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
from vclib import NOTES_DIR, ROOT, TEMPLATE_FILE, TEMPLATE_MARKERS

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


def fill(data: dict) -> str:
    keys = ["paper_url", "code_url", "summary", "arch", "task", "input", "output", "vocab",
            "params", "data", "license", "architecture", "innovation", "preprocessing",
            "tokenization", "pretrain", "downstream", "code_structure", "qa", "references"]
    merged = {k: "" for k in keys} | data | {"date": date.today().isoformat()}
    return TEMPLATE.format(**merged)


def find_node(nodes: list[vclib.EvoNode], query: str) -> vclib.EvoNode:
    q = query.lower()
    exact = [n for n in nodes if n.name.lower() == q]
    if exact:
        return exact[0]
    hits = [n for n in nodes if q in n.name.lower()]
    if len(hits) == 1:
        return hits[0]
    if hits:
        sys.exit("❌ 匹配到多个节点，请写全名：" + "、".join(n.name for n in hits))
    sys.exit(f"❌ 演化树上没有名为 “{query}” 的节点（python scripts/new_note.py --todo 查看待写节点）")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("node", nargs="?", help="演化树节点名，如 GenePT")
    ap.add_argument("--json", type=Path, help="结构化 JSON，生成完整笔记")
    ap.add_argument("--id", help="笔记 id（目录名），默认取节点名的小写形式")
    ap.add_argument("--todo", action="store_true", help="列出还没有笔记的节点")
    ap.add_argument("--example", action="store_true", help="打印 JSON 字段示例")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的笔记")
    a = ap.parse_args()

    if a.example:
        print(json.dumps(EXAMPLE, ensure_ascii=False, indent=2))
        return

    entries = vclib.parse_upstream()
    evo = vclib.load_evo()
    nodes = vclib.match_evo(evo, entries)

    if a.todo:
        notes, _ = vclib.scan_notes()
        vclib.link_notes(notes, entries)
        done_entries = {id(n.entry) for n in notes if n.entry is not None}
        done_titles = {n.title.lower() for n in notes}
        todo = [n for n in nodes if not ((n.entry is not None and id(n.entry) in done_entries)
                                         or n.name.lower() in done_titles)]
        for bkey, b in evo["branches"].items():
            for mkey, m in evo["modalities"].items():
                ns = sorted((n for n in todo if n.mod == mkey and m["branch"] == bkey), key=lambda n: -n.raw["y"])
                if ns:
                    print(f"{b['en']} · {m['en']}  ({len(ns)})")
                    for n in ns:
                        e = n.entry
                        print(f"   {n.name:<18} {(e.year + ' ' + e.venue) if e else '上游未收录'}")
        print(f"\n共 {len(todo)} / {len(nodes)} 个节点待写")
        return

    data = json.loads(a.json.read_text(encoding="utf-8")) if a.json else {}
    query = a.node or data.get("title")
    if not query:
        ap.print_help()
        sys.exit(1)
    node = find_node(nodes, query)
    entry = node.entry
    section = evo["modalities"][node.mod]["section"]

    nid = a.id or data.get("id") or vclib.slugify(node.name)
    dest = NOTES_DIR / section / nid / "README.md"
    taken = [p for p in NOTES_DIR.glob(f"**/{nid}/README.md") if p != dest]
    if taken:
        sys.exit(f"❌ 笔记 id “{nid}” 已被 {taken[0].relative_to(ROOT)} 使用，请用 --id 换一个")
    if dest.exists() and not a.force:
        sys.exit(f"❌ {dest.relative_to(ROOT)} 已存在（--force 覆盖）")

    if entry:
        data["paper_url"] = entry.url
        data.setdefault("year", entry.year)
        data.setdefault("venue", entry.venue)
    data["id"], data["title"] = nid, node.name

    if a.json:
        content = fill(data)
    else:
        _, body = vclib.parse_frontmatter(TEMPLATE_FILE.read_text(encoding="utf-8"))
        body = body.replace("[模型名称]", node.name)
        if entry:
            body = body.replace("[标题](链接)", f"[{entry.title}]({entry.url})")
            body = body.replace("| YYYY-MM |", f"| {entry.year} |").replace("| 期刊/会议 |", f"| {entry.venue} |")
        content = vclib.dump_frontmatter(
            {"id": nid, "title": node.name, "status": "draft", "paper": data.get("paper_url", "")}, body)
    if entry is None:
        content = content.replace("\n---\n", "\nupstream: false\n---\n", 1)

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    print(f"✅ 写入 {dest.relative_to(ROOT)}")
    print(f"   节点: {node.name}（{evo['modalities'][node.mod]['en']}）")
    if entry:
        print(f"   论文: [{entry.year} {entry.venue}] {entry.title}")

    if a.json:
        left = [m for m in TEMPLATE_MARKERS if m in content]
        if left:
            print(f"⚠️ 模板残留: {left}")

    subprocess.run([sys.executable, str(ROOT / "scripts" / "sync.py")], check=False)


if __name__ == "__main__":
    main()
