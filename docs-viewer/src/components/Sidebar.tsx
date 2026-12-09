import { useState } from 'react'
import { branchGroups, evo, notesById, upstream, type EvoNode } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'
import { useLang } from '../lib/i18n'

interface SidebarProps {
  route: Route
  navigate: (r: Route) => void
}

export function Sidebar({ route, navigate }: SidebarProps) {
  const [search, setSearch] = useState('')
  const { lang, t, name } = useLang()
  const q = search.trim().toLowerCase()
  const activeNode =
    route.kind === 'note' ? notesById.get(route.id)?.node : route.kind === 'overview' ? route.node : undefined

  const open = (n: EvoNode) =>
    n.note ? navigate({ kind: 'note', id: n.note }) : navigate({ kind: 'overview', node: n.name })

  const written = evo.nodes.filter((n) => n.note).length
  const groups = branchGroups
    .map((g) => ({
      ...g,
      mods: g.mods
        .map((m) => ({ ...m, nodes: m.nodes.filter((n) => !q || n.name.toLowerCase().includes(q)) }))
        .filter((m) => m.nodes.length > 0),
    }))
    .filter((g) => g.mods.length > 0)

  return (
    <aside className="sidebar">
      <button className="sidebar-header" onClick={() => navigate({ kind: 'overview' })}>
        <h1>🧬 VirtualCell</h1>
        <p className="subtitle">
          {t.siteTitle} · {t.notesCount} {written}/{evo.nodes.length}
        </p>
      </button>
      <div className="search-wrap">
        <input
          type="search"
          className="search-input"
          placeholder={t.search}
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>
      <nav className="nav">
        {groups.map((g) => {
          const mods = g.mods
          return (
            <div key={g.key} className="nav-group">
              <div className="nav-category" style={{ color: g.branch.color }}>
                {lang === 'en' ? g.branch.en : `${g.branch.en} · ${g.branch.zh}`}
              </div>
              {mods.map((m) => {
                return (
                  <div key={m.key} className="nav-mod">
                    <div className="nav-mod-title">
                      <span className="nav-swatch" style={{ background: m.mod.color }} />
                      {name(m.mod)}
                    </div>
                    <ul>
                      {m.nodes.map((n) => (
                        <li key={n.name}>
                          <button
                            className={`${activeNode === n.name ? 'active' : ''} ${n.note ? '' : 'todo'}`}
                            onClick={() => open(n)}
                          >
                            <span>{n.name}</span>
                            <span className="nav-year">{n.paper?.year ?? ''}</span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                )
              })}
            </div>
          )
        })}
        {groups.length === 0 && <div className="empty">{t.noMatch}</div>}
      </nav>
      <a className="sidebar-foot" href={upstream.url} target="_blank" rel="noopener noreferrer">
        {t.upstreamList}
      </a>
    </aside>
  )
}
