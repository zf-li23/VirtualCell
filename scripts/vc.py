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
  python scripts/vc.py link
        给“相关工作”一节的条目加链接：树上的模型 → 笔记；上游清单收录的 → 论文链接；
        其余按 scripts/refs.json（名字 → DOI 或论文链接）。sync 会报告仍未加链接的条目。
  python scripts/vc.py fetch [节点名 ...] [--all]
        把论文全文与代码准备到 cache/（不入库）：
          cache/papers/<id>.txt       论文全文（arXiv / 开放获取 / Europe PMC / 手动放入的 <id>.pdf）
          cache/papers/<id>.abs.txt   拿不到全文时的摘要
          cache/repos/<id>/           代码浅克隆
        拿不到全文的论文列入 cache/MANUAL.md：在浏览器中下载 PDF，存为 cache/papers/<id>.pdf 后重跑即可。
        论文正文中找到的代码仓库会写回 evo_tree.json 的 code 字段。
"""

from __future__ import annotations

import argparse
import html
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from difflib import SequenceMatcher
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
CACHE = ROOT / "cache"
REFS_FILE = ROOT / "scripts" / "refs.json"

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
            if ln.startswith("|") and not re.search(r"\| e\.g\. |\| 如 ", ln):
                continue
            out.append(ln)
    return out


def leftover_markers(body: str, markers: list[str]) -> list[str]:
    """整行与模板占位文字完全相同才算残留（避免正文里恰好出现 e.g. 之类被误报）。"""
    lines = {ln.strip() for ln in body.splitlines()}
    return [m for m in markers if m in lines]


GLANCE_ROWS = {"en": ("Parameters", "Training data"), "zh": ("参数量", "训练数据")}


def glance_problems(body: str, lang: str) -> list[str]:
    rows = set(re.findall(r"^\|\s*([^|]+?)\s*\|", body, re.M))
    missing = [r for r in GLANCE_ROWS[lang] if r not in rows]
    old = "Scale" if lang == "en" else "规模"
    out = [f"速览表缺少 {'、'.join(missing)} 行"] if missing else []
    if old in rows:
        out.append(f"速览表仍有旧的「{old}」行（应拆为 {' / '.join(GLANCE_ROWS[lang])}）")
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


def node_id(name: str) -> str:
    """节点名 → 笔记 id / 文件名，如 'Cell-GraphCompass' → 'cell-graphcompass'。"""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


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
    resolver = link_resolver(nodes, entries)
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
            left = leftover_markers(body, markers)
            if left:
                problems.append((path, f"存在模板占位文字: {left[:2]}"))
            problems += [(path, p) for p in glance_problems(body, "zh" if path.endswith(".zh.md") else "en")]
            empty = empty_sections(body)
            if empty:
                problems.append((path, f"有空章节: {empty[:4]}"))
        for path, body in ((where, nt.body), (f"notes/{nt.id}.zh.md", nt.zh)):
            if body and (sec := related_section(body)):
                _, miss = link_bullets(body[sec[0]:sec[1]], resolver)
                if miss:
                    problems.append((path, f"相关工作中有未加链接的条目（补到 scripts/refs.json 后运行 vc.py link）: {miss[:4]}"))
        if nt.zh is not None:
            h_en, h_zh = (len(re.findall(r"^## ", b, re.M)) for b in (nt.body, nt.zh))
            if h_en != h_zh:
                problems.append((where, f"中英文一级章节数不一致（英文 {h_en}，中文 {h_zh}）"))
    sha = tree_sha(evo)
    if sha and sha != evo.get("source_sha256"):
        problems.insert(0, ("evo_tree.json", "上游 figs/evo_tree.png 已变化：请对照新图更新 scripts/evo_tree.json，"
                                             "然后运行 python scripts/vc.py sync --accept-tree"))
    return evo, entries, nodes, notes, problems


# ---------------------------------------------------------------- related-work links

BULLET_RE = re.compile(r"^(\s*[-*]\s+)\*\*(.+?)\*\*", re.M)
PART_SPLIT = re.compile(r"(\s*/\s*|、|,\s*|\s+and\s+|\s*与\s*)")
MD_LINK = re.compile(r"(\[[^\]]+\]\((?:[^()\s]|\([^()\s]*\))+\))")


def related_section(body: str) -> tuple[int, int] | None:
    m = re.search(r"^## 5\..*?(?=^## 6\.|\Z)", body, re.S | re.M)
    return (m.start(), m.end()) if m else None


def link_resolver(nodes: list[Node], entries: list[Entry]):
    tree = {_alnum(n.name): (n.name, f"{node_id(n.name)}.md") for n in nodes}
    up = {}
    for e in entries:
        if e.short:
            up.setdefault(_alnum(e.short), e.url)
    refs = {_alnum(k): v for k, v in json.loads(REFS_FILE.read_text(encoding="utf-8")).items()}

    def resolve(name: str) -> str:
        key = _alnum(re.sub(r"\(.*?\)|（.*?）", "", name))
        if key in tree:
            return tree[key][1]
        return refs.get(key) or up.get(key, "")   # refs.json 可覆盖上游清单的匹配
    return resolve


def link_bullets(section: str, resolve) -> tuple[str, list[str]]:
    """给条目开头加粗的名字加链接，返回 (新文本, 仍未链接的名字)。"""
    missing: list[str] = []

    def fix(m: re.Match) -> str:
        out = []
        for chunk in MD_LINK.split(m.group(2)):   # 已有的链接原样保留，只拆分链接以外的文字
            if MD_LINK.fullmatch(chunk):
                out.append(chunk)
                continue
            for i, part in enumerate(PART_SPLIT.split(chunk)):
                name = part.strip()
                if i % 2 or not name or not re.search(r"\w", name):
                    out.append(part)
                    continue
                url = resolve(name)
                if url:
                    lead, trail = part[:len(part) - len(part.lstrip())], part[len(part.rstrip()):]
                    out.append(f"{lead}[{name}]({url}){trail}")
                else:
                    out.append(part)
                    missing.append(name)
        return f"{m.group(1)}**{''.join(out)}**"
    return BULLET_RE.sub(fix, section), missing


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
        d = {k: n.raw[k] for k in ("name", "x", "y", "mod", "ay", "code") if k in n.raw}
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
                   "filled": n.note.fm.get("filled", "")}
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
            code = n.raw.get("code", "")
            lines.append(f"| {st} | {name} | {paper} | {f'[{code.split("/")[2]}]({code})' if code else ''} |")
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


def cmd_link(a) -> int:
    _, entries, nodes, notes, _ = load()
    resolve = link_resolver(nodes, entries)
    changed, missing = 0, {}
    for nt in notes:
        for path in (NOTES / f"{nt.id}.md", NOTES / f"{nt.id}.zh.md"):
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            sec = related_section(text)
            if not sec:
                continue
            new, miss = link_bullets(text[sec[0]:sec[1]], resolve)
            for m in miss:
                missing.setdefault(m, []).append(path.name)
            if new != text[sec[0]:sec[1]]:
                path.write_text(text[:sec[0]] + new + text[sec[1]:], encoding="utf-8")
                changed += 1
    print(f"✅ 更新了 {changed} 个文件的相关工作链接")
    if missing:
        print(f"⚠️ {len(missing)} 个名字仍无链接（补到 scripts/refs.json 后重跑）：")
        for name, files in sorted(missing.items(), key=lambda x: x[0].lower()):
            print(f"  - {name}  ← {', '.join(sorted(set(files)))}")
    return 0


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
    nid = a.id or node_id(node.name)
    dest, dest_zh = NOTES / f"{nid}.md", NOTES / f"{nid}.zh.md"
    if dest.exists() or dest_zh.exists():
        sys.exit(f"❌ notes/{nid}.md 或 .zh.md 已存在，请用 --id 换一个")
    strip = lambda t: re.sub(r"\n*<!--.*?-->\n*", "\n\n", t, flags=re.S).lstrip("\n")   # 写作说明只留在模板里
    text = strip(TEMPLATE.read_text(encoding="utf-8")).replace("---\n\n#", "---\n\n#", 1)
    dest.write_text(text.replace("node:", f"node: {node.name}", 1).replace("[Model name]", node.name), encoding="utf-8")
    dest_zh.write_text(strip(TEMPLATE_ZH.read_text(encoding="utf-8")).replace("[模型名称]", node.name), encoding="utf-8")
    print(f"✅ 写入 notes/{nid}.md 与 notes/{nid}.zh.md（{node.name} · {evo['modalities'][node.raw['mod']]['en']}）")
    return cmd_sync(argparse.Namespace(check=False, accept_tree=False))


# ---------------------------------------------------------------- fetch

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
MIN_WORDS = 3000       # 网页抓取的正文少于这个词数视为没拿到全文
MIN_PDF_WORDS = 1500   # PDF 本身就是完整论文，只排除下载到错误文件的情况（workshop 论文可能很短）


def http_get(url: str, timeout: int = 40) -> tuple[bytes, str, str]:
    """返回 (内容, content-type, 最终 URL)；失败抛异常。"""
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", ""), r.geturl()


def pdf_to_text(data: bytes) -> str:
    r = subprocess.run(["pdftotext", "-q", "-", "-"], input=data, capture_output=True)
    return r.stdout.decode("utf-8", "replace")


def html_to_text(page: str) -> str:
    page = re.sub(r"(?is)<(script|style|nav|header|footer|noscript)\b.*?</\1>", " ", page)
    page = re.sub(r"(?i)<(br|p|div|h\d|li|tr|section)\b[^>]*>", "\n", page)
    text = html.unescape(re.sub(r"<[^>]+>", " ", page))
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()


def meta(page: str, name: str) -> str:
    m = re.search(r'<meta[^>]+(?:name|property)="' + re.escape(name) + r'"[^>]+content="([^"]+)"', page, re.I) \
        or re.search(r'<meta[^>]+content="([^"]+)"[^>]+(?:name|property)="' + re.escape(name) + r'"', page, re.I)
    return html.unescape(m.group(1)) if m else ""


PAYWALL = re.compile(r"Access through your institution|Buy article|Subscribe to this journal|Rent or buy"
                     r"|Purchase this article|Get full text access|Log in to view", re.I)


def is_full(text: str) -> bool:
    """参考文献之前的正文足够长才算全文（付费墙页面通常只有摘要和可用性声明）。"""
    if PAYWALL.search(text):
        return False
    cut = [m.start() for m in re.finditer(r"(?im)^\s*(references|bibliography)\s*$", text) if m.start() > len(text) * 0.2]
    body = text[:cut[0]] if cut else text
    return len(body.split()) >= MIN_WORDS


def pdf_ok(data: bytes) -> str:
    """是 PDF 且有足够文字时返回文本，否则返回空串。"""
    if data[:4] != b"%PDF":
        return ""
    text = pdf_to_text(data)
    return text if len(text.split()) >= MIN_PDF_WORDS else ""


_arxiv_lock = threading.Lock()


def arxiv_by_title(title: str) -> str:
    """按标题在 arXiv 找同一篇论文的预印本（会议、期刊论文常有），返回全文。"""
    norm = lambda t: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", t.lower())).strip()
    q = urllib.parse.quote(f'ti:"{re.sub(r"[^A-Za-z0-9 ]", " ", title)[:200]}"')
    with _arxiv_lock:   # arXiv API 要求请求间隔约 3 秒
        data, _, _ = http_get(f"https://export.arxiv.org/api/query?search_query={q}&max_results=5")
        time.sleep(3)
    for entry in re.findall(r"<entry>(.*?)</entry>", data.decode("utf-8", "replace"), re.S):
        t = re.search(r"<title>(.*?)</title>", entry, re.S)
        aid = re.search(r"<id>https?://arxiv\.org/abs/([^<]+?)(?:v\d+)?</id>", entry)
        if t and aid and SequenceMatcher(None, norm(t.group(1)), norm(title)).ratio() > 0.9:
            pdf, _, _ = http_get(f"https://arxiv.org/pdf/{aid.group(1)}", timeout=120)
            return pdf_ok(pdf)
    return ""


def epmc_fulltext(doi: str) -> str:
    """Europe PMC：已收录到 PMC 的开放全文（含作者手稿）。"""
    q = urllib.parse.quote(f'DOI:"{doi}"')
    data, _, _ = http_get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&format=json&resultType=lite")
    for r in json.loads(data)["resultList"]["result"]:
        if r.get("pmcid"):
            xml, _, _ = http_get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{r['pmcid']}/fullTextXML")
            return html_to_text(xml.decode("utf-8", "replace"))
    return ""


def fetch_direct(url: str) -> tuple[str, str, str, str]:
    """返回 (全文, 摘要, 失败原因, 页面文字)。全文非空即成功；页面文字用于找代码仓库。"""
    abstract, why = "", ""
    m = re.search(r"10\.(?:1101|64898)/[\d.]+", url) if "biorxiv" in url else None
    if m:   # bioRxiv 拒绝脚本访问，只能通过官方 API 拿摘要
        data, _, _ = http_get(f"https://api.biorxiv.org/details/biorxiv/{m.group(0)}")
        col = json.loads(data).get("collection") or [{}]
        pub = col[-1].get("published", "NA")
        if pub and pub != "NA":
            try:
                if (t := epmc_fulltext(pub)) and is_full(t):
                    return t, "", "", ""
            except Exception:
                pass
        return "", col[-1].get("abstract", ""), "bioRxiv 禁止脚本下载", ""
    m = re.search(r"arxiv\.org/(?:abs|pdf|html)/([\w.]+?)(?:v\d+)?(?:\.pdf)?$", url)
    if m:
        data, _, _ = http_get(f"https://arxiv.org/pdf/{m.group(1)}", timeout=120)
        return pdf_ok(data), "", "" if pdf_ok(data) else "arXiv PDF 无法解析", ""
    if "openreview.net/forum" in url:
        url = url.replace("/forum", "/pdf")
    url_doi = (re.search(r"10\.\d{4,}/[^\s?#]+", url) or [""])[0]
    try:
        data, _, final = http_get(url)
    except Exception as e:  # 出版商拒绝脚本访问时，按链接里的 DOI 去 Europe PMC 找开放全文
        if url_doi and (t := epmc_fulltext(url_doi)) and is_full(t):
            return t, "", "", ""
        return "", "", f"下载失败：{e}", ""
    if data[:4] == b"%PDF":
        return pdf_ok(data), "", "", ""
    page = data.decode("utf-8", "replace")
    abstract = meta(page, "citation_abstract") or meta(page, "dc.description") or meta(page, "description")
    pdf = meta(page, "citation_pdf_url")
    if pdf:   # PDF 最完整，优先使用
        try:
            d, _, _ = http_get(urllib.parse.urljoin(final, pdf), timeout=120)
            if t := pdf_ok(d):
                return t, "", "", ""
        except Exception:
            pass
    text = html_to_text(page)
    if is_full(text) and re.search(r"(?i)\bmethods?\b", text) and re.search(r"(?i)\breferences\b", text):
        return text, "", "", ""
    doi = meta(page, "citation_doi") or meta(page, "dc.identifier") or url_doi
    doi = re.sub(r"^(doi:|https?://doi\.org/)", "", doi, flags=re.I)
    if doi.startswith("10."):
        try:
            if (t := epmc_fulltext(doi)) and is_full(t):
                return t, "", "", ""
        except Exception:
            pass
    return "", abstract, "付费墙或页面不含全文", text


def fetch_paper(url: str, title: str) -> tuple[str, str, str, str]:
    """先按链接直接下载，失败时按标题找 arXiv 预印本。"""
    try:
        full, abstract, why, hint = fetch_direct(url)
    except Exception as e:  # noqa: BLE001
        full, abstract, why, hint = "", "", f"下载失败：{e}", ""
    if not full:
        try:
            if t := arxiv_by_title(title):
                return t, "", "", hint
        except Exception:
            pass
    return full, abstract, why, hint


def find_code(name: str, text: str) -> str:
    """在论文正文里找名字与模型相符、且确实存在的 GitHub 仓库。"""
    key = _alnum(name)
    for owner, repo in re.findall(r"github\.com/([\w.-]+)/([\w.-]+)", text):
        repo = repo.rstrip(".").removesuffix(".git")
        if key in _alnum(repo) or _alnum(repo) in key and len(_alnum(repo)) >= 4:
            url = f"https://github.com/{owner}/{repo}"
            try:
                http_get(url, timeout=20)   # PDF 换行可能把地址拼错，404 时跳过
                return url
            except Exception:
                continue
    return ""


def set_node_code(name: str, url: str) -> None:
    text = EVO_FILE.read_text(encoding="utf-8")
    pat = re.compile(r'(\{ "name": "' + re.escape(name) + r'",[^\n]*?) \}')
    EVO_FILE.write_text(pat.sub(lambda m: f'{m.group(1)}, "code": "{url}" }}', text, 1), encoding="utf-8")


# 只检出代码与文档（notebook、数据、权重写笔记用不上，常占数百 MB）
SPARSE = ["*.py", "*.md", "*.rst", "*.toml", "*.cfg", "*.yaml", "*.yml", "*.sh", "*.R", "*.jl",
          "requirements*.txt", "LICENSE*"]


def clone(url: str, dest: Path) -> str:
    if dest.exists():
        return ""
    env = os.environ | {"GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], capture_output=True, text=True, env=env, timeout=600)
    r = git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--quiet", url, str(dest))
    if r.returncode == 0:
        git("-C", str(dest), "sparse-checkout", "set", "--no-cone", *SPARSE)
        r = git("-C", str(dest), "checkout", "--quiet")
    if r.returncode:   # 不支持部分克隆的托管方（如 Hugging Face）：退回普通浅克隆，大文件仍不下载
        subprocess.run(["rm", "-rf", str(dest)])
        r = git("clone", "--depth", "1", "--quiet", url, str(dest))
    return r.stderr.strip().splitlines()[-1] if r.returncode else ""


def fetch_one(n: Node) -> dict:
    nid = node_id(n.name)
    papers = CACHE / "papers"
    txt, pdf, abs_ = papers / f"{nid}.txt", papers / f"{nid}.pdf", papers / f"{nid}.abs.txt"
    why_f = papers / f"{nid}.why"
    page = papers / f"{nid}.html"
    # 手动放入的 PDF / 网页比现有文本新时重新转换
    manual = max((f for f in (pdf, page) if f.exists()), key=lambda f: f.stat().st_mtime, default=None)
    if manual and txt.exists() and manual.stat().st_mtime > txt.stat().st_mtime:
        txt.unlink()
    res = {"node": n, "id": nid, "paper": "", "why": "", "code": n.raw.get("code", ""), "clone": ""}
    if txt.exists():
        res["paper"] = "cached"
    elif manual is pdf:
        txt.write_text(pdf_to_text(pdf.read_bytes()), encoding="utf-8")
        res["paper"] = "pdf"
    elif manual is page:   # 浏览器“另存为网页”保存的全文页面
        txt.write_text(html_to_text(page.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        res["paper"] = "html"
    elif n.entry is None:
        res["why"] = "上游未收录，没有论文链接"
    else:
        full, abstract, why, hint = fetch_paper(n.entry.url, n.entry.title)
        if full:
            txt.write_text(full, encoding="utf-8")
            res["paper"] = "downloaded"
        else:
            res["why"] = why or "下载内容过短，可能不是全文"
            if abstract:
                abs_.write_text(abstract, encoding="utf-8")
            if not res["code"]:
                res["code"] = res["found"] = find_code(n.name, hint)
    if res["paper"]:   # 有了全文，摘要与失败原因就没用了
        why_f.unlink(missing_ok=True)
        abs_.unlink(missing_ok=True)
    else:
        why_f.write_text(res["why"], encoding="utf-8")
    if not res["code"] and txt.exists():
        res["code"] = res["found"] = find_code(n.name, txt.read_text(encoding="utf-8"))
    if res["code"]:
        res["clone"] = clone(res["code"], CACHE / "repos" / nid)
    return res


def cmd_fetch(a) -> int:
    evo, _, nodes, _, _ = load()
    if a.all:
        targets = nodes
    else:
        want = {q.lower() for q in a.nodes}
        targets = [n for n in nodes if n.name.lower() in want]
        if missing := want - {n.name.lower() for n in targets}:
            sys.exit(f"❌ 演化树上没有这些节点：{', '.join(sorted(missing))}")
    (CACHE / "papers").mkdir(parents=True, exist_ok=True)
    (CACHE / "repos").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(fetch_one, targets))
    for r in results:
        if r.get("found"):
            set_node_code(r["node"].name, r["found"])
    print(f"本次：论文全文 {sum(1 for r in results if r['paper'])} / {len(results)}"
          f" · 代码仓库 {sum(1 for r in results if r['code'])} 个（从论文中新找到 {sum(1 for r in results if r.get('found'))} 个）")
    for r in results:
        if r["clone"]:
            print(f"  ⚠️ {r['node'].name} 克隆失败：{r['clone']}")
    # 清单按全部节点的当前状态生成（不只本次处理的节点）
    papers = CACHE / "papers"
    manual = [(n, node_id(n.name)) for n in nodes if not (papers / f"{node_id(n.name)}.txt").exists()]
    lines = ["# 需要手动下载的论文", "",
             "> 由 `python scripts/vc.py fetch` 生成。在浏览器中打开链接下载 PDF，"
             "存为 `cache/papers/<文件名>`，然后运行 `python scripts/vc.py fetch --all`。", "",
             "> PDF 打不开时，也可以打开全文网页（bioRxiv 链接后加 `.full`），另存为“网页，仅 HTML”，"
             "文件名用 `<id>.html`；或把全文复制粘贴到 `<id>.txt`。", "",
             f"共 {len(manual)} 篇。", "",
             "| 模型 | 文件名 | 原因 | 链接 |", "|---|---|---|---|"]
    for n, nid in sorted(manual, key=lambda x: x[0].name.lower()):
        why_f = papers / f"{nid}.why"
        why = why_f.read_text(encoding="utf-8") if why_f.exists() else "尚未运行 fetch"
        link = f"[{n.entry.year} {n.entry.venue}]({n.entry.url})" if n.entry else "—"
        lines.append(f"| {n.name} | `{nid}.pdf` | {why} | {link} |")
    if manual:
        (CACHE / "MANUAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        (CACHE / "MANUAL.md").unlink(missing_ok=True)
    print(f"全部节点：论文全文 {len(nodes) - len(manual)} / {len(nodes)}"
          + (f"；{len(manual)} 篇需要手动下载，清单见 cache/MANUAL.md" if manual else ""))
    if any(r.get("found") for r in results):
        cmd_sync(argparse.Namespace(check=False, accept_tree=False))
    return 0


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
    sub.add_parser("link", help="给相关工作条目加链接").set_defaults(func=cmd_link)
    s = sub.add_parser("fetch", help="下载论文全文与代码到 cache/")
    s.add_argument("nodes", nargs="*")
    s.add_argument("--all", action="store_true")
    s.set_defaults(func=cmd_fetch)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
