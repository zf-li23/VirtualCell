import { useEffect, useMemo, useState } from 'react'
import { entriesBySection, notesById, notesBySection, sectionsByPath, upstream, type Entry } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'

interface Props {
  path: string
  focus?: number
  navigate: (r: Route) => void
}

export function SectionView({ path, focus, navigate }: Props) {
  const section = sectionsByPath.get(path)
  const all = useMemo(() => entriesBySection.get(path) ?? [], [path])
  const external = (notesBySection.get(path) ?? []).filter((n) => n.entry == null)
  const [filter, setFilter] = useState('')
  const [onlyNotes, setOnlyNotes] = useState(false)

  const shown = useMemo(() => {
    const q = filter.trim().toLowerCase()
    return all.filter(
      (e) =>
        (!onlyNotes || e.noteId) &&
        (!q || e.title.toLowerCase().includes(q) || e.venue.toLowerCase().includes(q) || e.year.includes(q)),
    )
  }, [all, filter, onlyNotes])

  const withNotes = all.filter((e) => e.noteId).length

  useEffect(() => {
    if (focus == null) return
    requestAnimationFrame(() => {
      document.getElementById(`paper-${focus}`)?.scrollIntoView({ block: 'center' })
    })
  }, [focus, path])

  if (!section) return <div className="status error">未知分类：{path}</div>

  return (
    <div className="section-view">
      <p className="section-en">
        上游分类：
        <a href={`${upstream.url}#readme`} target="_blank" rel="noopener noreferrer">
          {section.en}
        </a>
      </p>
      <div className="section-toolbar">
        <input
          type="search"
          className="search-input"
          placeholder="筛选标题 / 期刊 / 年份…"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
        <label className="section-toggle">
          <input type="checkbox" checked={onlyNotes} onChange={(e) => setOnlyNotes(e.target.checked)} />
          只看有笔记（{withNotes}）
        </label>
        <span className="section-count">
          {shown.length} / {all.length} 篇
        </span>
      </div>

      <ol className="paper-list">
        {shown.map((e) => (
          <PaperRow key={e.index} entry={e} focused={e.index === focus} navigate={navigate} />
        ))}
      </ol>
      {shown.length === 0 && <div className="empty">没有匹配的论文</div>}

      {external.length > 0 && !filter && (
        <>
          <h3 className="section-subtitle">上游未收录的笔记</h3>
          <ol className="paper-list">
            {external.map((n) => (
              <li key={n.id} className="paper-row has-note">
                <div className="paper-meta">笔记</div>
                <div className="paper-main">
                  <button className="paper-title-btn" onClick={() => navigate({ kind: 'note', id: n.id })}>
                    {n.title}
                  </button>
                  {n.paper && (
                    <a className="paper-link" href={n.paper} target="_blank" rel="noopener noreferrer">
                      paper ↗
                    </a>
                  )}
                </div>
              </li>
            ))}
          </ol>
        </>
      )}
    </div>
  )
}

function PaperRow({ entry: e, focused, navigate }: { entry: Entry; focused: boolean; navigate: (r: Route) => void }) {
  const note = e.noteId ? notesById.get(e.noteId) : undefined
  return (
    <li id={`paper-${e.index}`} className={`paper-row ${note ? 'has-note' : ''} ${focused ? 'focused' : ''}`}>
      <div className="paper-meta">
        <span className="paper-year">{e.year}</span>
        <span className="paper-venue">{e.venue}</span>
      </div>
      <div className="paper-main">
        {note ? (
          <button className="paper-title-btn" onClick={() => navigate({ kind: 'note', id: note.id })}>
            {e.title}
          </button>
        ) : (
          <span className="paper-title">{e.title}</span>
        )}
        <span className="paper-links">
          {note && (
            <button className="note-badge" onClick={() => navigate({ kind: 'note', id: note.id })}>
              📗 笔记
            </button>
          )}
          {Object.entries(e.links).map(([k, url]) => (
            <a key={k} className="paper-link" href={url} target="_blank" rel="noopener noreferrer">
              {k} ↗
            </a>
          ))}
        </span>
      </div>
    </li>
  )
}
