// 演化树 + 笔记索引。
// 数据由 scripts/sync.py 生成到 src/generated/catalog.json（源头：scripts/evo_tree.json + 上游清单 + notes/），请勿手动修改该 JSON。
import raw from '../generated/catalog.json'

export type Point = [number, number]

export interface Paper {
  title: string
  venue: string
  year: string
  links: Record<string, string>
}

export interface EvoNode {
  name: string
  x: number
  y: number
  mod: string
  peer: boolean
  ay?: number
  paper?: Paper
  note?: string
}

export interface Branch {
  en: string
  zh: string
  color: string
  width: number
  trunk: Point[]
  label: { x: number; y: number; rotate: number }
}

export interface Modality {
  branch: string
  section: string
  en: string
  zh: string
  color: string
}

export interface NoteMeta {
  id: string
  title: string
  node: string
  path: string
  status: string
  paper: string
  code: string
  filled: string
}

interface RawCatalog {
  upstream: { url: string; commit: string }
  evo: {
    viewBox: [number, number, number, number]
    axis: { x: number; top: number; bottom: number; years: Record<string, number> }
    branches: Record<string, Branch>
    modalities: Record<string, Modality>
    nodes: EvoNode[]
  }
  notes: NoteMeta[]
}

const data = raw as unknown as RawCatalog

export const upstream = data.upstream
export const evo = data.evo
export const notes = data.notes
export const notesById = new Map(notes.map((n) => [n.id, n]))
export const nodesByName = new Map(evo.nodes.map((n) => [n.name, n]))

/** 侧边栏 / 进度统计用：分支 → 模态 → 节点（按图中位置自下而上，即由早到晚） */
export interface ModGroup {
  key: string
  mod: Modality
  nodes: EvoNode[]
}
export interface BranchGroup {
  key: string
  branch: Branch
  mods: ModGroup[]
}

export const branchGroups: BranchGroup[] = Object.entries(evo.branches).map(([key, branch]) => ({
  key,
  branch,
  mods: Object.entries(evo.modalities)
    .filter(([, m]) => m.branch === key)
    .map(([mk, mod]) => ({
      key: mk,
      mod,
      nodes: evo.nodes.filter((n) => n.mod === mk).sort((a, b) => b.y - a.y),
    }))
    .filter((g) => g.nodes.length > 0),
}))

export function nodeOfNote(note: NoteMeta): EvoNode | undefined {
  return nodesByName.get(note.node)
}

/** 解析笔记 Markdown 中指向其他笔记的相对链接，例如 ../scgpt/README.md */
export function resolveNoteLink(href: string): string | null {
  const clean = href.split('#')[0].split('?')[0].replace(/^(\.\.?\/)+/, '')
  if (!clean) return null
  const hit = notes.find((n) => n.path === clean || n.path.endsWith('/' + clean))
  return hit?.id ?? null
}
