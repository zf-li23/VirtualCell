import { useEffect } from 'react'
import type { NoteMeta } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'
import { useNoteContent } from '../hooks/useNoteContent'
import { Markdown } from './Markdown'
import { TableOfContents } from './TableOfContents'
import { FrontmatterCard } from './FrontmatterCard'
import { useLang } from '../lib/i18n'

interface NoteViewerProps {
  note: NoteMeta
  navigate: (r: Route) => void
}

export function NoteViewer({ note, navigate }: NoteViewerProps) {
  const { lang, t } = useLang()
  const { content, loading, error, fallback } = useNoteContent(note, lang)

  // 笔记加载完成后，若 URL 带 #anchor 则滚动到对应标题
  useEffect(() => {
    if (loading || error || !content) return
    const hash = window.location.hash
    if (hash.length <= 1) return
    const id = decodeURIComponent(hash.slice(1))
    requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
  }, [loading, error, content])

  return (
    <div className="content-with-toc">
      <article className="markdown-body">
        <FrontmatterCard note={note} navigate={navigate} />
        {loading && <div className="status">{t.loading}</div>}
        {fallback && <div className="status notice">{t.noZh}</div>}
        {error && <div className="status error">{t.loadFailed}: {error}</div>}
        {!loading && !error && (
          <Markdown content={content} onNavigate={(id) => navigate({ kind: 'note', id })} />
        )}
      </article>
      {!loading && !error && <TableOfContents key={note.id} />}
    </div>
  )
}
