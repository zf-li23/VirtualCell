#!/usr/bin/env python3
"""
vc.py — VirtualCell 唯一的维护脚本。

数据源：
  scripts/evo_tree.json                              演化树（上游 figs/evo_tree.png 的结构化重建）
  awesome-foundation-model-single-cell-papers/       上游论文清单（git submodule）
  notes/<id>.md                                      英文笔记（源语言），frontmatter 的 node 字段指向树上的节点
  notes/<id>.zh.md                                   对应的中文版（无 frontmatter，章节与英文版一致）

用法：
  python scripts/vc.py sync [--check] [--accept-tree]
        生成 docs-viewer/src/generated/catalog.json 与 PLAN.md，并打印校验问题。
        --check        有问题时非零退出（CI 用）
        --accept-tree  已按上游新版 evo_tree.png 更新 evo_tree.json 后，记录新图的哈希
  python scripts/vc.py new <节点名> [--id <id>]
        基于 notes/_template.md 与 _template.zh.md 为树上的节点创建中英文 draft 笔记
  python scripts/vc.py todo
        列出还没有笔记的节点
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "notes"
TEMPLATE = NOTES / "_template.md"
TEMPLATE_ZH = NOTES / "_template.zh.md"
EVO_FILE = ROOT / "scripts" / "evo_tree.json"
UPSTREAM_DIR = ROOT / "awesome-foundation-model-single-cell-papers"
UPSTREAM_URL = "https://github.com/OmicsML/awesome-foundation-model-single-cell-papers"
CATALOG_OUT = ROOT / "docs-viewer" / "src" / "generated" / "catalog.json"
PLAN_OUT = ROOT / "PLAN.md"

def template_markers() -> list[str]:
    """模板里的占位文字（提示语、占位标题、示例表格行）；出现在 done 笔记里说明没填完。"""
    out = []
    for t in (TEMPLATE, TEMPLATE_ZH):
        body = re.sub(r"<!--.*?-->", "", parse_note(t).body, flags=re.S)
        for ln in body.splitlines():
            ln = ln.strip()
            if not ln or ln.startswith(("```", "|---")) or ln.startswith("# "):
                continue
            if ln.startswith("#") and "[" not in ln:
                continue
            if ln.startswith("|") and not re.search(r"e\.g\. |\| 如 |parameters ·|参数量 ·", ln):
                continue
            out.append(ln)
    return out


def empty_sections(body: str) -> list[str]:
    """返回没有正文的标题（## 或 ###）。"""
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    out, head, lines = [], None, []
    for ln in body.splitlines() + ["## END"]:
        m = re.match(r"^(#{2,3}) (.+)$", ln)
        if m:
            if head and not any(l.strip() and l.strip() != "---" for l in lines):
                out.append(head)
            head, lines = m.group(2).strip(), []
        else:
            lines.append(ln)
    # 只有子标题、没有直接正文的一级标题不算空
    subs = set(re.findall(r"^## (.+)$", body, re.M))
    return [h for h in out if not (h in subs and re.search(r"^## " + re.escape(h) + r"\s*\n+###", body, re.M))]


# ---------------------------------------------------------------- upstream

ENTRY_RE = re.compile(r"^\s*\d+\.\s*\[(\d{4})\s*([^\]]*)\]\s*\*\*(.+?)\*\*(.*)$")
# URL 里可能含一层括号，如 cell.com/.../S0092-8674(24)01332-1
LINK_RE = re.compile(r"\[\[([^\]]+)\]\]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)")


@dataclass
class Entry:
    heading: str            # 上游标题路径，如 "Single-Cell Foundation Models > Unimodal scFMs > scRNA-seq"
    year: str
    venue: str
    title: str
    links: dict[str, str]   # {"paper": url, "code": url, ...}

    @property
    def url(self) -> str:
        return self.links.get("paper") or next(iter(self.links.values()), "")

    @property
    def short(self) -> str:
        """标题冒号前的模型名，如 'scGPT'；没有则返回空串。"""
        head = self.title.split(":", 1)[0].strip() if ":" in self.title else ""
        return head if len(head) <= 40 else ""


def parse_upstream() -> list[Entry]:
    readme = UPSTREAM_DIR / "README.md"
    if not readme.exists():
        sys.exit(f"❌ 找不到 {readme.relative_to(ROOT)}，请先运行 git submodule update --init")
    entries, h = [], [None, None, None]
    for ln in readme.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(#{2,4}) (.+)$", ln)
        if m:
            lvl = len(m.group(1)) - 2
            h[lvl:] = [m.group(2).strip()] + [None] * (2 - lvl)
            continue
        m = ENTRY_RE.match(ln)
        if m and h[0] not in (None, "Catalog", "Citation"):
            links = {k.strip().lower(): u for k, u in LINK_RE.findall(m.group(4))}
            heading = " > ".join(x for x in h if x)
            entries.append(Entry(heading, m.group(1), m.group(2).strip(), m.group(3).strip(), links))
    return entries


def upstream_commit() -> str:
    r = subprocess.run(["git", "-C", str(UPSTREAM_DIR), "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip()


# ---------------------------------------------------------------- evo tree

@dataclass
class Node:
    raw: dict
    entry: Entry | None = None
    note: Note | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.raw["name"]


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def match_nodes(evo: dict, entries: list[Entry]) -> list[Node]:
    """把节点匹配到上游条目，并检查节点模态与上游分类一致。"""
    nodes = []
    scfm = [e for e in entries if e.heading.startswith("Single-Cell Foundation Models")]
    for raw in evo["nodes"]:
        n = Node(raw)
        nodes.append(n)
        mod = evo["modalities"].get(raw["mod"])
        if mod is None:
            n.problems.append(f"未知模态 {raw['mod']}")
            continue
        if raw.get("upstream") is False:
            continue
        if raw.get("match"):
            cands = [e for e in entries if e.title.startswith(raw["match"])]
        else:
            cands = [e for e in entries if _alnum(e.short) == _alnum(n.name)]
            if not cands:
                pat = re.compile(r"(?<![\w-])" + re.escape(n.name.lower()) + r"(?![\w-])")
                cands = [e for e in scfm if pat.search(e.title.lower())]
        if not cands:
            n.problems.append("在上游清单中找不到对应论文（可设置 match 或 upstream: false）")
            continue
        same = [e for e in cands if e.heading == mod["upstream"]]
        n.entry = (same or cands)[0]
        if not same:
            n.problems.append(f"模态 {raw['mod']} 对应「{mod['upstream']}」，但上游将其归入「{n.entry.heading}」")
    seen: dict[int, str] = {}
    for n in nodes:
        if n.entry is not None:
            if id(n.entry) in seen:
                n.problems.append(f"与节点 {seen[id(n.entry)]} 匹配到同一篇论文")
            seen[id(n.entry)] = n.name
    return nodes


def tree_sha(evo: dict) -> str:
    p = ROOT / evo["source"]
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


# ---------------------------------------------------------------- notes

FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


@dataclass
class Note:
    id: str
    fm: dict[str, str]
    body: str
    zh: str | None = None   # 中文版正文


def parse_note(p: Path) -> Note:
    text = p.read_text(encoding="utf-8")
    m = FM_RE.match(text)
    fm = {}
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                fm[k.strip()] = v.strip()
    return Note(p.stem, fm, text[m.end():] if m else text)


def scan_notes() -> tuple[list[Note], list[str]]:
    """返回 (笔记, 没有对应英文版的中文文件)。"""
    notes = [parse_note(p) for p in sorted(NOTES.glob("*.md"))
             if not p.name.startswith("_") and not p.name.endswith(".zh.md")]
    ids = {n.id: n for n in notes}
    orphans = []
    for p in sorted(NOTES.glob("[!_]*.zh.md")):
        nid = p.name[:-len(".zh.md")]
        if nid in ids:
            ids[nid].zh = parse_note(p).body
        else:
            orphans.append(p.name)
    return notes, orphans


def load() -> tuple[dict, list[Entry], list[Node], list[Note], list[tuple[str, str]]]:
    """加载并关联全部数据，返回 (evo, entries, nodes, notes, problems)。"""
    evo = json.loads(EVO_FILE.read_text(encoding="utf-8"))
    entries = parse_upstream()
    nodes = match_nodes(evo, entries)
    notes, orphans = scan_notes()
    by_name = {n.name: n for n in nodes}
    markers = template_markers()
    problems = [(f"节点 {n.name}", p) for n in nodes for p in n.problems]
    problems += [(f"notes/{o}", "没有对应的英文版") for o in orphans]
    for nt in notes:
        where = f"notes/{nt.id}.md"
        node = by_name.get(nt.fm.get("node", ""))
        if node is None:
            problems.append((where, f"node「{nt.fm.get('node', '')}」不是演化树上的节点"))
            continue
        if node.note is not None:
            problems.append((where, f"节点 {node.name} 已有笔记 notes/{node.note.id}.md"))
            continue
        node.note = nt
        if nt.fm.get("status") != "done":
            continue
        if nt.zh is None:
            problems.append((where, f"status 为 done 但缺少中文版 notes/{nt.id}.zh.md"))
        for path, body in ((where, nt.body), (f"notes/{nt.id}.zh.md", nt.zh)):
            if body is None:
                continue
            left = [m for m in markers if m in body]
            if left:
                problems.append((path, f"存在模板占位文字: {left[:2]}"))
            empty = empty_sections(body)
            if empty:
                problems.append((path, f"有空章节: {empty[:4]}"))
        if nt.zh is not None:
            h_en, h_zh = (len(re.findall(r"^## ", b, re.M)) for b in (nt.body, nt.zh))
            if h_en != h_zh:
                problems.append((where, f"中英文一级章节数不一致（英文 {h_en}，中文 {h_zh}）"))
    sha = tree_sha(evo)
    if sha and sha != evo.get("source_sha256"):
        problems.insert(0, ("evo_tree.json", "上游 figs/evo_tree.png 已变化：请对照新图更新 scripts/evo_tree.json，"
                                             "然后运行 python scripts/vc.py sync --accept-tree"))
    return evo, entries, nodes, notes, problems


def by_modality(evo: dict, nodes: list[Node]):
    """按 分支 → 模态 分组，组内按图中位置自下而上（由早到晚）。"""
    for bkey, b in evo["branches"].items():
        for mkey, m in evo["modalities"].items():
            ns = sorted((n for n in nodes if n.raw["mod"] == mkey), key=lambda n: -n.raw["y"])
            if m["branch"] == bkey and ns:
                yield b, m, ns


# ---------------------------------------------------------------- commands

def build_catalog(evo: dict, nodes: list[Node]) -> dict:
    out = []
    for n in nodes:
        d = {k: n.raw[k] for k in ("name", "x", "y", "mod", "ay") if k in n.raw}
        d["peer"] = bool(n.raw.get("peer"))
        if n.entry:
            d["paper"] = {"title": n.entry.title, "venue": n.entry.venue, "year": n.entry.year, "links": n.entry.links}
        if n.note:
            d["note"] = n.note.id
        out.append(d)
    return {
        "upstream": {"url": UPSTREAM_URL, "commit": upstream_commit()},
        "evo": {k: evo[k] for k in ("viewBox", "axis", "branches", "modalities")} | {"nodes": out},
        "notes": [{"id": n.note.id, "node": n.name, "zh": n.note.zh is not None, "status": n.note.fm.get("status", ""),
                   "code": n.note.fm.get("code_url", ""), "filled": n.note.fm.get("filled", "")}
                  for n in nodes if n.note],
    }


def build_plan(evo: dict, nodes: list[Node]) -> str:
    done = sum(1 for n in nodes if n.note and n.note.fm.get("status") == "done")
    lines = ["# 进度", "",
             "> 本文件由 `python scripts/vc.py sync` 自动生成，请勿手动修改。", "",
             f"演化树共 {len(nodes)} 个节点：已完成 {done}，草稿 {sum(1 for n in nodes if n.note) - done}，"
             f"待写 {sum(1 for n in nodes if not n.note)}。", ""]
    icon = {"done": "✅", "draft": "📝"}
    for b, m, ns in by_modality(evo, nodes):
        lines += [f"## {b['zh']} · {m['zh']}", "", "| | 模型 | 论文 | 代码 |", "|---|---|---|---|"]
        for n in ns:
            st = icon.get(n.note.fm.get("status", ""), "📝") if n.note else "⬜"
            name = f"[{n.name}](notes/{n.note.id}.md)" if n.note else n.name
            e = n.entry
            paper = f"[{e.year} {e.venue}]({e.url})" if e else "上游未收录"
            code = n.note.fm.get("code_url", "") if n.note else ""
            lines.append(f"| {st} | {name} | {paper} | {f'[GitHub]({code})' if code else ''} |")
        lines.append("")
    return "\n".join(lines)


def cmd_sync(a) -> int:
    evo, entries, nodes, notes, problems = load()
    if a.accept_tree:
        sha = tree_sha(evo)
        text = EVO_FILE.read_text(encoding="utf-8")
        EVO_FILE.write_text(re.sub(r'"source_sha256": "[0-9a-f]*"', f'"source_sha256": "{sha}"', text, 1),
                            encoding="utf-8")
        problems = [p for p in problems if p[0] != "evo_tree.json"]
        print(f"✅ 已记录上游演化树哈希 {sha[:12]}")
    CATALOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_OUT.write_text(json.dumps(build_catalog(evo, nodes), ensure_ascii=False, separators=(",", ":")) + "\n",
                           encoding="utf-8")
    PLAN_OUT.write_text(build_plan(evo, nodes) + "\n", encoding="utf-8")
    print(f"演化树 {len(nodes)} 个节点 · 笔记 {sum(1 for n in nodes if n.note)} 篇 · 上游论文 {len(entries)} 篇"
          f" → {CATALOG_OUT.relative_to(ROOT)}, {PLAN_OUT.relative_to(ROOT)}")
    if problems:
        print(f"\n⚠️ {len(problems)} 个问题：")
        for where, what in problems:
            print(f"  - {where}: {what}")
    return 1 if (a.check and problems) else 0


def cmd_todo(a) -> int:
    evo, _, nodes, _, _ = load()
    todo = [n for n in nodes if not n.note]
    for b, m, ns in by_modality(evo, todo):
        print(f"{b['en']} · {m['en']}  ({len(ns)})")
        for n in ns:
            print(f"   {n.name:<18} {f'{n.entry.year} {n.entry.venue}' if n.entry else '上游未收录'}")
    print(f"\n共 {len(todo)} / {len(nodes)} 个节点待写")
    return 0


def cmd_new(a) -> int:
    evo, _, nodes, _, _ = load()
    q = a.node.lower()
    hits = [n for n in nodes if n.name.lower() == q] or [n for n in nodes if q in n.name.lower()]
    if len(hits) != 1:
        sys.exit("❌ 匹配到多个节点，请写全名：" + "、".join(n.name for n in hits) if hits
                 else f"❌ 演化树上没有名为「{a.node}」的节点（python scripts/vc.py todo 查看待写节点）")
    node = hits[0]
    if node.note:
        sys.exit(f"❌ 节点 {node.name} 已有笔记 notes/{node.note.id}.md")
    nid = a.id or re.sub(r"[^a-z0-9]+", "-", node.name.lower()).strip("-")
    dest, dest_zh = NOTES / f"{nid}.md", NOTES / f"{nid}.zh.md"
    if dest.exists() or dest_zh.exists():
        sys.exit(f"❌ notes/{nid}.md 或 .zh.md 已存在，请用 --id 换一个")
    text = TEMPLATE.read_text(encoding="utf-8")
    dest.write_text(text.replace("node:", f"node: {node.name}", 1).replace("[Model name]", node.name), encoding="utf-8")
    dest_zh.write_text(TEMPLATE_ZH.read_text(encoding="utf-8").replace("[模型名称]", node.name), encoding="utf-8")
    print(f"✅ 写入 notes/{nid}.md 与 notes/{nid}.zh.md（{node.name} · {evo['modalities'][node.raw['mod']]['en']}）")
    return cmd_sync(argparse.Namespace(check=False, accept_tree=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync", help="生成 catalog.json 与 PLAN.md 并校验")
    s.add_argument("--check", action="store_true")
    s.add_argument("--accept-tree", action="store_true")
    s.set_defaults(func=cmd_sync)
    s = sub.add_parser("new", help="为树上的节点创建笔记")
    s.add_argument("node")
    s.add_argument("--id")
    s.set_defaults(func=cmd_new)
    sub.add_parser("todo", help="列出待写节点").set_defaults(func=cmd_todo)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
