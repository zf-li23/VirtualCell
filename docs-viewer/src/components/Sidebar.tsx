import { useMemo, useState } from 'react'
import { entries, entriesBySection, notes, notesBySection, sectionTitle, tree } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'

interface SidebarProps {
  route: Route
  navigate: (r: Route) => void
}

const MAX_PAPER_HITS = 60

export function Sidebar({ route, navigate }: SidebarProps) {
  const [search, setSearch] = useState('')
  const q = search.trim().toLowerCase()

  const activeSection =
    route.kind === 'section'
      ? route.path
      : route.kind === 'note'
        ? notes.find((n) => n.id === route.id)?.section
        : undefined

  return (
    <aside className="sidebar">
      <button className="sidebar-header" onClick={() => navigate({ kind: 'overview' })}>
        <h1>🧬 VirtualCell</h1>
        <p className="subtitle">单细胞基础模型论文笔记</p>
      </button>
      <div className="search-wrap">
        <input
          type="search"
          className="search-input"
          placeholder={`搜索 ${entries.length} 篇论文 / ${notes.length} 篇笔记…`}
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>
      <nav className="nav">
        {q ? (
          <SearchResults q={q} navigate={navigate} />
        ) : (
          tree.map((top) => (
            <div key={top.slug} className="nav-group">
              <div className="nav-category">{top.zh}</div>
              <ul>
                {top.sections.map((sec) => {
                  const ns = notesBySection.get(sec.path) ?? []
                  const total = entriesBySection.get(sec.path)?.length ?? 0
                  const isActive = route.kind === 'section' && route.path === sec.path
                  return (
                    <li key={sec.path}>
                      <button
                        className={`nav-section ${isActive ? 'active' : ''} ${ns.length ? '' : 'nav-section-empty'}`}
                        onClick={() => navigate({ kind: 'section', path: sec.path })}
                        title={sec.en}
                      >
                        <span>{sec.path === top.slug ? '全部论文' : sec.zh}</span>
                        <span className="nav-count">
                          {ns.length > 0 && <b>{ns.length}</b>}
                          {ns.length > 0 && '/'}
                          {total}
                        </span>
                      </button>
                      {ns.length > 0 && (activeSection === sec.path || ns.length <= 12) && (
                        <ul className="nav-notes">
                          {ns.map((n) => (
                            <li key={n.id}>
                              <button
                                className={route.kind === 'note' && route.id === n.id ? 'active' : ''}
                                onClick={() => navigate({ kind: 'note', id: n.id })}
                              >
                                {n.title}
                              </button>
                            </li>
                          ))}
                        </ul>
                      )}
                    </li>
                  )
                })}
              </ul>
            </div>
          ))
        )}
      </nav>
    </aside>
  )
}

function SearchResults({ q, navigate }: { q: string; navigate: (r: Route) => void }) {
  const { noteHits, paperHits } = useMemo(() => {
    const noteHits = notes.filter((n) => n.title.toLowerCase().includes(q) || n.id.includes(q))
    const paperHits = entries.filter(
      (e) => !e.noteId && (e.title.toLowerCase().includes(q) || e.venue.toLowerCase().includes(q)),
    )
    return { noteHits, paperHits }
  }, [q])

  if (!noteHits.length && !paperHits.length) return <div className="empty">没有匹配的论文或笔记</div>

  return (
    <>
      {noteHits.length > 0 && (
        <div className="nav-group">
          <div className="nav-category">笔记 · {noteHits.length}</div>
          <ul>
            {noteHits.map((n) => (
              <li key={n.id}>
                <button onClick={() => navigate({ kind: 'note', id: n.id })}>
                  {n.title}
                  <span className="nav-hint">{sectionTitle(n.section)}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
      {paperHits.length > 0 && (
        <div className="nav-group">
          <div className="nav-category">
            其他论文 · {paperHits.length}
            {paperHits.length > MAX_PAPER_HITS && `（显示前 ${MAX_PAPER_HITS}）`}
          </div>
          <ul>
            {paperHits.slice(0, MAX_PAPER_HITS).map((e) => (
              <li key={e.index}>
                <button onClick={() => navigate({ kind: 'section', path: e.section, focus: e.index })}>
                  <span className="nav-paper-title">{e.title}</span>
                  <span className="nav-hint">
                    {e.year} · {e.venue}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  )
}
