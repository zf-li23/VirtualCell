#!/usr/bin/env python3
"""
sync.py — 合并 演化树(evo_tree.json) + 上游论文清单 + 本地笔记，生成前端数据并校验。

输出:
  docs-viewer/src/generated/catalog.json   演化树（含每个节点的论文信息与笔记）+ 笔记索引
  REPO_MAP.md                              笔记 ↔ 论文 ↔ 代码仓库 对照表

用法:
  python scripts/sync.py                 # 生成 + 打印校验问题
  python scripts/sync.py --check         # 有问题时以非零状态退出（CI 使用）
  python scripts/sync.py --fix           # 笔记目录与节点模态不一致时，自动 git mv 到正确分类
  python scripts/sync.py --accept-tree   # 已按上游新版 evo_tree.png 更新 evo_tree.json 后，记录新图的哈希
"""

from __future__ import annotations

import json
import subprocess
import sys

import vclib
from vclib import EVO_FILE, NOTES_DIR, ROOT, UPSTREAM_DIR

CATALOG_OUT = ROOT / "docs-viewer" / "src" / "generated" / "catalog.json"
REPO_MAP_OUT = ROOT / "REPO_MAP.md"
UPSTREAM_URL = "https://github.com/OmicsML/awesome-foundation-model-single-cell-papers"


def upstream_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(UPSTREAM_DIR), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def note_node_map(notes, nodes) -> dict[str, vclib.EvoNode]:
    """笔记 id → 演化树节点（优先按论文匹配，上游未收录的节点按标题匹配）。"""
    by_entry = {id(n.entry): n for n in nodes if n.entry is not None}
    by_name = {n.name.lower(): n for n in nodes}
    out = {}
    for nt in notes:
        node = by_entry.get(id(nt.entry)) if nt.entry is not None else None
        if node is None and nt.fm.get("upstream", "").lower() == "false":
            node = by_name.get(nt.title.lower())
        if node is not None:
            out[nt.id] = node
    return out


def build_catalog(evo, nodes, notes, n2node) -> dict:
    node_note = {n2node[nt.id].name: nt for nt in notes if nt.id in n2node}
    out_nodes = []
    for n in nodes:
        d = {k: n.raw[k] for k in ("name", "x", "y", "mod") if k in n.raw}
        d["peer"] = bool(n.raw.get("peer"))
        if "ay" in n.raw:
            d["ay"] = n.raw["ay"]
        if n.entry is not None:
            d["paper"] = {"title": n.entry.title, "venue": n.entry.venue, "year": n.entry.year, "links": n.entry.links}
        if n.name in node_note:
            d["note"] = node_note[n.name].id
        out_nodes.append(d)
    return {
        "upstream": {"url": UPSTREAM_URL, "commit": upstream_commit()},
        "evo": {k: evo[k] for k in ("viewBox", "axis", "branches", "modalities")} | {"nodes": out_nodes},
        "notes": [
            {"id": nt.id, "title": nt.title, "node": n2node[nt.id].name, "path": nt.rel,
             "status": nt.fm.get("status", ""), "paper": nt.fm.get("paper", ""),
             "code": nt.fm.get("code_url", ""), "filled": nt.fm.get("filled", "")}
            for nt in notes if nt.id in n2node
        ],
    }


def build_repo_map(evo, notes, n2node) -> str:
    lines = [
        "# 笔记 ↔ 论文 ↔ 代码仓库",
        "",
        "> ⚠️ 本文件由 `scripts/sync.py` 自动生成，请勿手动修改。",
        f"> 笔记只覆盖上游 [{UPSTREAM_URL.split('/')[-1]}]({UPSTREAM_URL}) 演化树（`figs/evo_tree.png`）上的模型。",
        "",
        f"共 {len(n2node)} / {len(evo['nodes'])} 个节点已有笔记。",
        "",
    ]
    for bkey, b in evo["branches"].items():
        for mkey, m in evo["modalities"].items():
            if m["branch"] != bkey:
                continue
            ns = [nt for nt in notes if nt.id in n2node and n2node[nt.id].mod == mkey]
            if not ns:
                continue
            lines += [f"## {b['en']} · {m['en']}", "", f"`notes/{m['section']}/`", "",
                      "| 笔记 | 论文 | 代码 |", "|---|---|---|"]
            for nt in sorted(ns, key=lambda x: x.title.lower()):
                e = n2node[nt.id].entry
                paper = nt.fm.get("paper", "")
                label = f"{e.venue} {e.year}" if e else "上游未收录"
                p = f"[{label}]({paper})" if paper else label
                code = nt.fm.get("code_url", "")
                c = f"[{code.split('//')[-1]}]({code})" if code else "—"
                lines.append(f"| [{nt.title}](notes/{nt.rel}) | {p} | {c} |")
            lines.append("")
    return "\n".join(lines)


def fix_sections(evo, notes, n2node) -> int:
    moved = 0
    for nt in notes:
        node = n2node.get(nt.id)
        if node is None:
            continue
        want = evo["modalities"][node.mod]["section"]
        if nt.section == want:
            continue
        dest = NOTES_DIR / want / nt.id
        if dest.exists():
            print(f"  ⚠️ 跳过 {nt.rel}：目标已存在")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "mv", str(nt.path.parent), str(dest)], cwd=ROOT, check=True)
        print(f"  📦 {nt.section}/{nt.id} → {want}/{nt.id}")
        moved += 1
    for d in sorted(NOTES_DIR.rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return moved


def load_all():
    entries = vclib.parse_upstream()
    evo = vclib.load_evo()
    nodes = vclib.match_evo(evo, entries)
    notes, stray = vclib.scan_notes()
    vclib.link_notes(notes, entries)
    return entries, evo, nodes, notes, stray


def main() -> int:
    check = "--check" in sys.argv
    try:
        entries, evo, nodes, notes, stray = load_all()
    except vclib.UpstreamError as e:
        print(f"❌ {e}")
        return 1

    sha = vclib.evo_source_sha256(evo)
    if "--accept-tree" in sys.argv:
        text = EVO_FILE.read_text(encoding="utf-8")
        text = text.replace(f'"source_sha256": "{evo["source_sha256"]}"', f'"source_sha256": "{sha}"', 1)
        EVO_FILE.write_text(text, encoding="utf-8")
        evo["source_sha256"] = sha
        print(f"✅ 已记录上游演化树哈希 {sha[:12]}")

    n2node = note_node_map(notes, nodes)
    if "--fix" in sys.argv and fix_sections(evo, notes, n2node):
        entries, evo, nodes, notes, stray = load_all()
        n2node = note_node_map(notes, nodes)

    CATALOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_OUT.write_text(json.dumps(build_catalog(evo, nodes, notes, n2node), ensure_ascii=False,
                                      separators=(",", ":")) + "\n", encoding="utf-8")
    REPO_MAP_OUT.write_text(build_repo_map(evo, notes, n2node) + "\n", encoding="utf-8")

    done = sum(1 for nt in notes if nt.id in n2node and nt.fm.get("status") == "done")
    print(f"演化树 {len(nodes)} 个节点 · 已有笔记 {len(n2node)}（done {done}）· 上游论文 {len(entries)} 篇")
    print(f"✅ 写入 {CATALOG_OUT.relative_to(ROOT)}、{REPO_MAP_OUT.relative_to(ROOT)}")

    problems: list[tuple[str, str]] = []
    if sha and sha != evo.get("source_sha256"):
        problems.append(("evo_tree.json", "上游 figs/evo_tree.png 已变化：请对照新图更新 scripts/evo_tree.json，"
                                          "然后运行 python scripts/sync.py --accept-tree"))
    problems += [(f"节点 {n.name}", p) for n in nodes for p in n.problems]
    for nt in notes:
        node = n2node.get(nt.id)
        if node is None:
            problems.append((nt.rel, "不对应演化树上的任何节点（本仓库只为树上的模型写笔记）"))
            continue
        want = evo["modalities"][node.mod]["section"]
        if nt.section != want:
            problems.append((nt.rel, f"节点 {node.name} 的模态对应分类 {want}，笔记却在 {nt.section}（--fix 可自动移动）"))
        problems += [(nt.rel, p) for p in nt.problems if not p.startswith("上游已将该论文归入")]
    problems += [(s, "README.md 不在合法分类目录 notes/<分类>/<id>/ 下") for s in stray]
    ids = [nt.id for nt in notes]
    problems += [(i, "笔记 id（目录名）重复") for i in sorted({i for i in ids if ids.count(i) > 1})]
    names = [n.name for n in n2node.values()]
    problems += [(f"节点 {nm}", "有多篇笔记") for nm in sorted({nm for nm in names if names.count(nm) > 1})]

    if problems:
        print(f"\n⚠️ {len(problems)} 个问题：")
        for where, what in problems:
            print(f"  - {where}: {what}")
    return 1 if (check and problems) else 0


if __name__ == "__main__":
    sys.exit(main())
