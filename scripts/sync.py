#!/usr/bin/env python3
"""
sync.py — 把上游论文清单与本地笔记合并，生成前端数据并做校验。

输出:
  docs-viewer/src/generated/catalog.json   前端使用的分类树 + 全量论文 + 笔记索引
  REPO_MAP.md                              笔记 ↔ 论文 ↔ 代码仓库 对照表

用法:
  python scripts/sync.py            # 生成 + 打印校验问题
  python scripts/sync.py --check    # 有问题时以非零状态退出（适合 CI）
  python scripts/sync.py --fix      # 上游调整了论文分类时，自动 git mv 笔记到新分类
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date

import vclib
from vclib import NOTES_DIR, ROOT, UPSTREAM_DIR

CATALOG_OUT = ROOT / "docs-viewer" / "src" / "generated" / "catalog.json"
REPO_MAP_OUT = ROOT / "REPO_MAP.md"
UPSTREAM_URL = "https://github.com/OmicsML/awesome-foundation-model-single-cell-papers"


def upstream_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(UPSTREAM_DIR), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def build_catalog(tops, entries, notes) -> dict:
    tree = []
    for t in tops:
        node = {"slug": t["slug"], "zh": t["zh"], "en": t["heading"], "children": []}
        if not t["children"]:
            node["path"] = t["slug"]
        for c in t["children"]:
            node["children"].append({"path": f'{t["slug"]}/{c["slug"]}', "zh": c["zh"], "en": c["heading"]})
        tree.append(node)

    entry_index = {id(e): i for i, e in enumerate(entries)}
    note_by_entry = {id(n.entry): n.id for n in notes if n.entry is not None}
    return {
        "upstream": {"url": UPSTREAM_URL, "commit": upstream_commit()},
        "tree": tree,
        "entries": [
            {"s": e.section, "y": e.year, "v": e.venue, "t": e.title, "l": e.links,
             **({"n": note_by_entry[id(e)]} if id(e) in note_by_entry else {})}
            for e in entries
        ],
        "notes": [
            {"id": n.id, "title": n.title, "section": n.section, "path": n.rel,
             "status": n.fm.get("status", ""), "paper": n.fm.get("paper", ""),
             "code": n.fm.get("code_url", ""), "filled": n.fm.get("filled", ""),
             "entry": entry_index[id(n.entry)] if n.entry is not None else None}
            for n in notes
        ],
    }


def build_repo_map(by_heading, notes) -> str:
    zh = {s.path: s.zh for s in by_heading.values()}
    order = [s.path for s in by_heading.values()]
    lines = [
        "# 笔记 ↔ 论文 ↔ 代码仓库",
        "",
        "> ⚠️ 本文件由 `scripts/sync.py` 自动生成，请勿手动修改。",
        "> 修改笔记 frontmatter（`paper` / `code_url`）后重新运行 `python scripts/sync.py`。",
        f"> 分类与论文清单来自上游 [{UPSTREAM_URL.split('/')[-1]}]({UPSTREAM_URL})。",
        "",
        f"共 {len(notes)} 篇笔记。",
        "",
    ]
    for sec in order:
        ns = [n for n in notes if n.section == sec]
        if not ns:
            continue
        lines += [f"## {zh[sec]}", "", f"`notes/{sec}/`", "", "| 笔记 | 论文 | 代码 |", "|---|---|---|"]
        for n in sorted(ns, key=lambda n: n.id):
            paper = n.fm.get("paper", "")
            label = (n.entry.venue + " " + n.entry.year) if n.entry else "上游未收录"
            p = f"[{label}]({paper})" if paper else label
            code = n.fm.get("code_url", "")
            c = f"[{code.split('//')[-1]}]({code})" if code else "—"
            lines.append(f"| [{n.title}](notes/{n.rel}) | {p} | {c} |")
        lines.append("")
    return "\n".join(lines)


def fix_sections(notes) -> int:
    moved = 0
    for n in notes:
        if n.entry is None or n.entry.section == n.section:
            continue
        dest = NOTES_DIR / n.entry.section / n.id
        if dest.exists():
            print(f"  ⚠️ 跳过 {n.rel}：目标 {dest.relative_to(ROOT)} 已存在")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "mv", str(n.path.parent), str(dest)], cwd=ROOT, check=True)
        print(f"  📦 {n.section}/{n.id} → {n.entry.section}/{n.id}")
        moved += 1
    for d in sorted(NOTES_DIR.rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return moved


def main() -> int:
    check = "--check" in sys.argv
    try:
        tops, by_heading = vclib.load_taxonomy()
        entries = vclib.parse_upstream()
    except vclib.UpstreamError as e:
        print(f"❌ {e}")
        return 1
    notes, stray = vclib.scan_notes()
    vclib.link_notes(notes, entries)

    if "--fix" in sys.argv and fix_sections(notes):
        notes, stray = vclib.scan_notes()
        vclib.link_notes(notes, entries)

    ids = [n.id for n in notes]
    dup_ids = sorted({i for i in ids if ids.count(i) > 1})

    CATALOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_OUT.write_text(json.dumps(build_catalog(tops, entries, notes), ensure_ascii=False,
                                      separators=(",", ":")) + "\n", encoding="utf-8")
    REPO_MAP_OUT.write_text(build_repo_map(by_heading, notes) + "\n", encoding="utf-8")

    linked = sum(1 for n in notes if n.entry)
    print(f"上游论文 {len(entries)} 篇 · 本地笔记 {len(notes)} 篇（{linked} 篇对应上游条目）")
    print(f"✅ 写入 {CATALOG_OUT.relative_to(ROOT)}、{REPO_MAP_OUT.relative_to(ROOT)}")

    problems = [(n.rel, p) for n in notes for p in n.problems]
    problems += [(s, "README.md 不在合法分类目录 notes/<分类>/<id>/ 下") for s in stray]
    problems += [(i, "笔记 id（目录名）重复") for i in dup_ids]
    if problems:
        print(f"\n⚠️ {len(problems)} 个问题：")
        for where, what in problems:
            print(f"  - {where}: {what}")
        if any("上游已将该论文归入" in p for _, p in problems):
            print("\n提示：运行 python scripts/sync.py --fix 可自动移动到上游的新分类。")
    return 1 if (check and problems) else 0


if __name__ == "__main__":
    sys.exit(main())
