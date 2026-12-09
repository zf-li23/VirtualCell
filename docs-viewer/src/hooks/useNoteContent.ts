import { useEffect, useState } from 'react'
import type { NoteMeta } from '../lib/catalog'

/** 去掉 YAML frontmatter（元数据已在 catalog 中） */
function stripFrontmatter(text: string): string {
  const m = text.match(/^---\s*\n[\s\S]*?\n---\s*\n/)
  return m ? text.slice(m[0].length) : text
}

const cache = new Map<string, string>()

interface State {
  id: string | null
  content: string
  error: string | null
}

export function useNoteContent(note: NoteMeta | null) {
  const id = note?.id ?? null
  const path = note ? `${note.id}.md` : null
  const [state, setState] = useState<State>({ id: null, content: '', error: null })

  useEffect(() => {
    if (!id || !path || cache.has(id)) return
    let cancelled = false
    fetch(`${import.meta.env.BASE_URL}notes/${path}`)
      .then((r) => {
        if (!r.ok) throw new Error(`加载失败：${r.status} ${r.statusText}`)
        return r.text()
      })
      .then((text) => {
        const body = stripFrontmatter(text)
        cache.set(id, body)
        if (!cancelled) setState({ id, content: body, error: null })
      })
      .catch((err: unknown) => {
        if (!cancelled) setState({ id, content: '', error: err instanceof Error ? err.message : String(err) })
      })
    return () => {
      cancelled = true
    }
  }, [id, path])

  if (!id) return { content: '', loading: false, error: null }
  const cached = cache.get(id)
  if (cached != null) return { content: cached, loading: false, error: null }
  if (state.id === id && state.error) return { content: '', loading: false, error: state.error }
  return { content: '', loading: true, error: null }
}
