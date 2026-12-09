import { useEffect, useState } from 'react'
import type { NoteMeta } from '../lib/catalog'
import type { Lang } from '../lib/i18n'

/** Strip YAML frontmatter (metadata lives in the catalog). */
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

/** English source is notes/<id>.md; the Chinese version is notes/<id>.zh.md (falls back to English if missing). */
export function useNoteContent(note: NoteMeta | null, lang: Lang) {
  const fallback = lang === 'zh' && !!note && !note.zh
  const path = note ? (lang === 'zh' && note.zh ? `${note.id}.zh.md` : `${note.id}.md`) : null
  const id = path
  const [state, setState] = useState<State>({ id: null, content: '', error: null })

  useEffect(() => {
    if (!id || !path || cache.has(id)) return
    let cancelled = false
    fetch(`${import.meta.env.BASE_URL}notes/${path}`)
      .then((r) => {
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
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

  if (!id) return { content: '', loading: false, error: null, fallback }
  const cached = cache.get(id)
  if (cached != null) return { content: cached, loading: false, error: null, fallback }
  if (state.id === id && state.error) return { content: '', loading: false, error: state.error, fallback }
  return { content: '', loading: true, error: null, fallback }
}
