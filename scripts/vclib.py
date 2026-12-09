"""
vclib — VirtualCell 笔记工具的公共库。

- 解析上游论文清单 (awesome-foundation-model-single-cell-papers/README.md)
- 读取分类定义 (scripts/taxonomy.json)
- 扫描本地笔记 (notes/<section>/<id>/README.md) 并按论文 URL 与上游条目匹配
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = ROOT / "notes"
UPSTREAM_DIR = ROOT / "awesome-foundation-model-single-cell-papers"
UPSTREAM_README = UPSTREAM_DIR / "README.md"
TAXONOMY_FILE = ROOT / "scripts" / "taxonomy.json"
TEMPLATE_FILE = NOTES_DIR / "_template.md"

# 模板残留标记：出现在 done 笔记里说明没填完
TEMPLATE_MARKERS = [
    "一句话总结：这个模型的核心思想和技术路线",
    "用 ASCII 艺术图展示整体流程",
    "│Encoder  │  ← 组件名",
    "[组件1 名称]",
    "[组件2 名称]",
    "### 3.1 [创新点1]",
    "模型与 X 模型的核心区别是什么",
    "笔记最后更新：YYYY-MM-DD",
    "[相关论文1]",
]


# ---------------------------------------------------------------- taxonomy

@dataclass
class Section:
    path: str            # 例如 "scfm/unimodal-scrna" 或 "surveys"
    heading: str         # 上游完整标题路径，例如 "Single-Cell Foundation Models > Unimodal scFMs > scRNA-seq"
    zh: str
    parent: str | None   # 一级分类 slug（自身为一级时为 None）


def load_taxonomy() -> tuple[list[dict], dict[str, Section]]:
    """返回 (原始一级分类列表, {上游标题路径: Section})。"""
    data = json.loads(TAXONOMY_FILE.read_text(encoding="utf-8"))
    by_heading: dict[str, Section] = {}
    for top in data["sections"]:
        if not top["children"]:
            by_heading[top["heading"]] = Section(top["slug"], top["heading"], top["zh"], None)
        for ch in top["children"]:
            full = f'{top["heading"]} > {ch["heading"]}'
            by_heading[full] = Section(f'{top["slug"]}/{ch["slug"]}', full, ch["zh"], top["slug"])
    return data["sections"], by_heading


def section_paths() -> set[str]:
    _, by_heading = load_taxonomy()
    return {s.path for s in by_heading.values()}


# ---------------------------------------------------------------- upstream

@dataclass
class Entry:
    section: str          # 本地 section path
    year: str
    venue: str
    title: str
    links: dict[str, str]  # {"paper": url, "dataset": url, ...}
    line: int

    @property
    def url(self) -> str:
        return self.links.get("paper") or next(iter(self.links.values()), "")

    @property
    def short(self) -> str:
        """标题冒号前的模型名，如 'scGPT'；没有则返回空串。"""
        if ":" in self.title:
            head = self.title.split(":", 1)[0].strip()
            if 0 < len(head) <= 40:
                return head
        return ""


ENTRY_RE = re.compile(r"^\s*\d+\.\s*\[(\d{4})\s*([^\]]*)\]\s*\*\*(.+?)\*\*(.*)$")
# URL 里可能含一层括号，如 cell.com/.../S0092-8674(24)01332-1
LINK_RE = re.compile(r"\[\[([^\]]+)\]\]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)")


class UpstreamError(Exception):
    pass


def parse_upstream(text: str | None = None) -> list[Entry]:
    if text is None:
        if not UPSTREAM_README.exists():
            raise UpstreamError(
                f"找不到 {UPSTREAM_README.relative_to(ROOT)}，请先运行 git submodule update --init"
            )
        text = UPSTREAM_README.read_text(encoding="utf-8")
    _, by_heading = load_taxonomy()
    entries: list[Entry] = []
    unknown: dict[str, int] = {}
    h2 = h3 = h4 = None
    for i, ln in enumerate(text.splitlines(), 1):
        if ln.startswith("## "):
            h2, h3, h4 = ln[3:].strip(), None, None
            continue
        if ln.startswith("### "):
            h3, h4 = ln[4:].strip(), None
            continue
        if ln.startswith("#### "):
            h4 = ln[5:].strip()
            continue
        m = ENTRY_RE.match(ln)
        if not m or h2 in (None, "Catalog", "Citation"):
            continue
        heading = " > ".join(x for x in (h2, h3, h4) if x)
        sec = by_heading.get(heading)
        if sec is None:
            unknown[heading] = unknown.get(heading, 0) + 1
            continue
        links = {k.strip().lower(): u for k, u in LINK_RE.findall(m.group(4))}
        entries.append(Entry(sec.path, m.group(1), m.group(2).strip(), m.group(3).strip(), links, i))
    if unknown:
        lines = "\n".join(f"  - {h} ({n} 条)" for h, n in unknown.items())
        raise UpstreamError(f"上游出现 taxonomy.json 中未定义的分类，请补充映射：\n{lines}")
    return entries


def norm_url(u: str) -> str:
    u = u.strip().lower().split("#", 1)[0]
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    u = u.rstrip("/")
    u = re.sub(r"(\.full|\.abstract|\.pdf|\.full\.pdf)$", "", u)
    u = re.sub(r"v\d+$", "", u) if "rxiv.org" in u or "arxiv.org" in u else u
    return u


# ---------------------------------------------------------------- notes

FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    m = FM_RE.match(text)
    if not m:
        return {}, text
    fm: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fm[k.strip()] = v.strip()
    return fm, text[m.end():]


FM_ORDER = ["id", "title", "status", "filled", "paper", "code_url", "upstream"]


def dump_frontmatter(fm: dict[str, str], body: str) -> str:
    keys = [k for k in FM_ORDER if k in fm] + [k for k in fm if k not in FM_ORDER]
    lines = [f"{k}: {fm[k]}" for k in keys if fm[k] != ""]
    return "---\n" + "\n".join(lines) + "\n---\n" + body.lstrip("\n")


@dataclass
class Note:
    id: str
    section: str
    path: Path            # 绝对路径
    fm: dict[str, str]
    body: str
    entry: Entry | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def rel(self) -> str:
        return self.path.relative_to(NOTES_DIR).as_posix()

    @property
    def title(self) -> str:
        if self.fm.get("title"):
            return self.fm["title"]
        m = re.search(r"^# (.+?)(?: 学习笔记)?\s*$", self.body, re.M)
        return m.group(1) if m else self.id


def scan_notes() -> tuple[list[Note], list[str]]:
    """返回 (笔记列表, 不在合法分类目录下的 README 路径)。"""
    valid = section_paths()
    notes, stray = [], []
    for p in sorted(NOTES_DIR.rglob("README.md")):
        rel = p.relative_to(NOTES_DIR)
        sec = rel.parent.parent.as_posix()
        if sec not in valid:
            stray.append(rel.as_posix())
            continue
        fm, body = parse_frontmatter(p.read_text(encoding="utf-8"))
        notes.append(Note(rel.parent.name, sec, p, fm, body))
    return notes, stray


def link_notes(notes: list[Note], entries: list[Entry]) -> None:
    """按 frontmatter `paper` 与上游条目匹配，并记录问题。"""
    by_url: dict[str, list[Entry]] = {}
    for e in entries:
        for u in e.links.values():
            by_url.setdefault(norm_url(u), []).append(e)
    for n in notes:
        external = n.fm.get("upstream", "").lower() == "false"
        paper = n.fm.get("paper", "")
        cands = by_url.get(norm_url(paper), []) if paper else []
        if cands:
            same = [e for e in cands if e.section == n.section]
            n.entry = same[0] if same else cands[0]
            if not same:
                n.problems.append(f"上游已将该论文归入 {n.entry.section}（当前在 {n.section}）")
            if external:
                n.problems.append("标记了 upstream: false，但上游已收录该论文，可删除该标记")
        elif not external:
            n.problems.append("frontmatter 的 paper 未在上游找到（上游可能改了链接或删除了论文）；"
                              "若确认上游不收录，请加 upstream: false")
        if n.fm.get("status") == "done":
            left = [m for m in TEMPLATE_MARKERS if m in n.body]
            if left:
                n.problems.append(f"存在模板残留: {left[:3]}")


def slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:40].strip("-")


# ---------------------------------------------------------------- evo tree

EVO_FILE = ROOT / "scripts" / "evo_tree.json"


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@dataclass
class EvoNode:
    raw: dict
    entry: Entry | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.raw["name"]

    @property
    def mod(self) -> str:
        return self.raw["mod"]


def load_evo() -> dict:
    return json.loads(EVO_FILE.read_text(encoding="utf-8"))


def evo_source_sha256(evo: dict) -> str:
    import hashlib
    p = ROOT / evo["source"]
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def match_evo(evo: dict, entries: list[Entry]) -> list[EvoNode]:
    """把演化树节点匹配到上游条目，并检查节点模态与上游分类是否一致。"""
    mods = evo["modalities"]
    out: list[EvoNode] = []
    for raw in evo["nodes"]:
        n = EvoNode(raw)
        if raw["mod"] not in mods:
            n.problems.append(f"未知模态 {raw['mod']}")
            out.append(n)
            continue
        want = mods[raw["mod"]]["section"]
        if raw.get("upstream") is False:
            out.append(n)
            continue
        if raw.get("match"):
            cands = [e for e in entries if e.title.startswith(raw["match"])]
        else:
            key = _alnum(raw["name"])
            cands = [e for e in entries if _alnum(e.short) == key]
            if not cands:
                pat = re.compile(r"(?<![\w-])" + re.escape(raw["name"].lower()) + r"(?![\w-])")
                cands = [e for e in entries if e.section.startswith("scfm/") and pat.search(e.title.lower())]
        if not cands:
            n.problems.append("在上游清单中找不到对应论文（可设置 match 或 upstream: false）")
        else:
            same = [e for e in cands if e.section == want]
            n.entry = same[0] if same else cands[0]
            if not same:
                n.problems.append(f"模态 {raw['mod']} 对应 {want}，但上游将其归入 {n.entry.section}")
        out.append(n)
    seen: dict[int, str] = {}
    for n in out:
        if n.entry is not None:
            if id(n.entry) in seen:
                n.problems.append(f"与节点 {seen[id(n.entry)]} 匹配到同一篇论文")
            seen[id(n.entry)] = n.name
    return out
