// 上游论文清单 + 本地笔记索引。
// 数据由 scripts/sync.py 生成到 src/generated/catalog.json，请勿手动修改该 JSON。
import raw from '../generated/catalog.json'

/** 上游论文条目（字段名压缩以减小体积） */
interface RawEntry {
  s: string // section path
  y: string // year
  v: string // venue
  t: string // title
  l: Record<string, string> // links: paper / dataset / ...
  n?: string // 对应笔记 id
}

export interface Entry {
  index: number
  section: string
  year: string
  venue: string
  title: string
  links: Record<string, string>
  noteId?: string
}

export interface NoteMeta {
  id: string
  title: string
  section: string
  path: string
  status: string
  paper: string
  code: string
  filled: string
  entry: number | null
}

export interface Section {
  path: string
  zh: string
  en: string
  topZh: string
}

interface RawTop {
  slug: string
  zh: string
  en: string
  path?: string
  children: { path: string; zh: string; en: string }[]
}

interface RawCatalog {
  upstream: { url: string; commit: string }
  tree: RawTop[]
  entries: RawEntry[]
  notes: NoteMeta[]
}

const data = raw as unknown as RawCatalog

export const upstream = data.upstream

export const entries: Entry[] = data.entries.map((e, index) => ({
  index,
  section: e.s,
  year: e.y,
  venue: e.v,
  title: e.t,
  links: e.l,
  noteId: e.n,
}))

export const notes: NoteMeta[] = data.notes
export const notesById = new Map(notes.map((n) => [n.id, n]))

/** 一级分类，每个一级分类下是若干叶子分类（无子分类的一级分类自身即叶子） */
export interface TopGroup {
  slug: string
  zh: string
  en: string
  sections: Section[]
}

export const tree: TopGroup[] = data.tree.map((t) => ({
  slug: t.slug,
  zh: t.zh,
  en: t.en,
  sections: t.path
    ? [{ path: t.path, zh: t.zh, en: t.en, topZh: t.zh }]
    : t.children.map((c) => ({ ...c, topZh: t.zh })),
}))

export const sectionsByPath = new Map(tree.flatMap((t) => t.sections).map((s) => [s.path, s]))

function groupBy<T>(list: T[], key: (x: T) => string): Map<string, T[]> {
  const m = new Map<string, T[]>()
  for (const x of list) {
    const k = key(x)
    const arr = m.get(k)
    if (arr) arr.push(x)
    else m.set(k, [x])
  }
  return m
}

export const entriesBySection = groupBy(entries, (e) => e.section)
export const notesBySection = groupBy(notes, (n) => n.section)

export function entryOfNote(note: NoteMeta): Entry | undefined {
  return note.entry == null ? undefined : entries[note.entry]
}

/** 分类的完整中文名，如 “单细胞基础模型 / 单模态 · scRNA-seq” */
export function sectionTitle(path: string): string {
  const s = sectionsByPath.get(path)
  if (!s) return path
  return s.zh === s.topZh ? s.zh : `${s.topZh} / ${s.zh}`
}

/** 解析笔记 Markdown 中指向其他笔记的相对链接，例如 ../scgpt/README.md */
export function resolveNoteLink(href: string): string | null {
  const clean = href.split('#')[0].split('?')[0].replace(/^(\.\.?\/)+/, '')
  if (!clean) return null
  const hit = notes.find((n) => n.path === clean || n.path.endsWith('/' + clean))
  return hit?.id ?? null
}
