import { useState } from 'react'
import { branchGroups, evo, upstream } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'
import { EvoTree } from './EvoTree'
import { useLang } from '../lib/i18n'

interface OverviewProps {
  selected?: string
  navigate: (r: Route, replace?: boolean) => void
}

export function Overview({ selected, navigate }: OverviewProps) {
  const [highlight, setHighlight] = useState<string | null>(null)
  const { t, name } = useLang()
  const total = evo.nodes.length
  const written = evo.nodes.filter((n) => n.note).length

  return (
    <div className="overview">
      <p className="overview-intro">
        {t.introBefore}
        <a href={upstream.url} target="_blank" rel="noopener noreferrer">
          awesome-foundation-model-single-cell-papers
        </a>
        {t.introAfter}
      </p>

      <div className="progress">
        <div className="progress-bar" role="progressbar" aria-valuenow={written} aria-valuemin={0} aria-valuemax={total}>
          <div className="progress-fill" style={{ width: `${(written / total) * 100}%` }} />
        </div>
        <span className="progress-text">
          {t.notes} <b>{written}</b> / {total}
        </span>
      </div>

      <EvoTree
        selected={selected}
        highlightMod={highlight}
        onSelect={(name) => navigate({ kind: 'overview', node: name }, true)}
        onOpenNote={(id) => navigate({ kind: 'note', id })}
      />

      <div className="legend">
        {branchGroups.map((g) => (
          <div key={g.key} className="legend-group">
            <div className="legend-branch" style={{ color: g.branch.color }}>
              {name(g.branch)}
            </div>
            {g.mods.map((m) => {
              const done = m.nodes.filter((n) => n.note).length
              const active = highlight === m.key
              return (
                <button
                  key={m.key}
                  className={`legend-item ${active ? 'active' : ''}`}
                  onClick={() => setHighlight(active ? null : m.key)}
                  title={t.upstreamSection + m.mod.upstream}
                >
                  <span className="legend-swatch" style={{ background: m.mod.color }} />
                  {name(m.mod)}
                  <span className="legend-count">
                    {done}/{m.nodes.length}
                  </span>
                </button>
              )
            })}
          </div>
        ))}
        <div className="legend-group legend-key">
          <span className="legend-chip filled">{t.hasNote}</span>
          <span className="legend-chip dashed">{t.noNote}</span>
          <span>{t.peer}</span>
          {upstream.commit && (
            <span className="legend-commit">
              {t.upstream} <code>{upstream.commit}</code>
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
