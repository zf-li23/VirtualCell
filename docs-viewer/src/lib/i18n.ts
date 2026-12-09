// UI language: English by default; the header button switches to Chinese.
import { useSyncExternalStore } from 'react'

export type Lang = 'en' | 'zh'

const KEY = 'vc-lang'
const listeners = new Set<() => void>()

function read(): Lang {
  const q = new URLSearchParams(window.location.search).get('lang')
  if (q === 'zh' || q === 'en') return q
  try {
    return localStorage.getItem(KEY) === 'zh' ? 'zh' : 'en'
  } catch {
    return 'en'
  }
}

let current: Lang = read()
document.documentElement.lang = current === 'zh' ? 'zh-CN' : 'en'

export function setLang(lang: Lang) {
  current = lang
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en'
  try {
    localStorage.setItem(KEY, lang)
  } catch {
    /* storage unavailable: keep in memory only */
  }
  listeners.forEach((l) => l())
}

function subscribe(l: () => void) {
  listeners.add(l)
  return () => listeners.delete(l)
}

const STRINGS = {
  en: {
    siteTitle: 'Single-Cell Foundation Model Evolution Tree',
    notesCount: 'notes',
    search: 'Search models…',
    noMatch: 'No matching models',
    upstreamList: 'Full upstream paper list ↗',
    locate: 'Locate in the evolution tree',
    introBefore: 'The single-cell foundation model evolution tree from ',
    introAfter:
      '. The three trunks are the three upstream scFM categories, and node colours mark data modalities. Click a solid node to read its note; dashed nodes have no note yet.',
    notes: 'Notes',
    upstreamSection: 'Upstream section: ',
    hasNote: 'Has note',
    noNote: 'Note pending',
    peer: '* peer-reviewed',
    upstream: 'Upstream',
    openNote: ' (open note)',
    pendingNote: ' (note pending)',
    close: 'Close',
    notInUpstream: 'Not yet in the upstream paper list',
    readNote: 'Read note →',
    todo: '📝 Note pending',
    paper: 'Paper',
    tree: 'Tree',
    code: 'Code',
    status: 'Status',
    done: '🟢 Done',
    draft: '🟡 Draft',
    loading: 'Loading…',
    loadFailed: 'Failed to load',
    toc: 'Contents',
    noZh: '中文版尚未完成，以下为英文原文。',
    switchTo: '中文',
  },
  zh: {
    siteTitle: '单细胞基础模型演化树',
    notesCount: '笔记',
    search: '搜索模型…',
    noMatch: '没有匹配的模型',
    upstreamList: '上游完整论文清单 ↗',
    locate: '在演化树中定位',
    introBefore: '上游 ',
    introAfter:
      ' 的单细胞基础模型演化树。三条主干对应上游的三类 scFM，节点颜色对应数据模态。点击实心节点阅读笔记，虚线节点表示笔记待写。',
    notes: '笔记',
    upstreamSection: '上游分类：',
    hasNote: '已有笔记',
    noNote: '笔记待写',
    peer: '* 已同行评审',
    upstream: '上游',
    openNote: '（打开笔记）',
    pendingNote: '（笔记待写）',
    close: '关闭',
    notInUpstream: '上游论文清单暂未收录',
    readNote: '阅读笔记 →',
    todo: '📝 笔记待写',
    paper: '论文',
    tree: '演化树',
    code: '代码',
    status: '状态',
    done: '🟢 已完成',
    draft: '🟡 撰写中',
    loading: '加载中…',
    loadFailed: '加载失败',
    toc: '目录',
    noZh: '中文版尚未完成，以下为英文原文。',
    switchTo: 'English',
  },
} as const

export type Strings = { [K in keyof (typeof STRINGS)['en']]: string }

export function useLang(): { lang: Lang; t: Strings; name: (o: { en: string; zh: string }) => string } {
  const lang = useSyncExternalStore(subscribe, () => current)
  return { lang, t: STRINGS[lang], name: (o) => o[lang] }
}
