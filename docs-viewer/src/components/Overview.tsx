import { useState } from 'react'
import { branchGroups, evo, upstream } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'
import { EvoTree } from './EvoTree'

interface OverviewProps {
  selected?: string
  navigate: (r: Route, replace?: boolean) => void
}

export function Overview({ selected, navigate }: OverviewProps) {
  const [highlight, setHighlight] = useState<string | null>(null)
  const total = evo.nodes.length
  const written = evo.nodes.filter((n) => n.note).length

  return (
    <div className="overview">
      <p className="overview-intro">
        上游{' '}
        <a href={upstream.url} target="_blank" rel="noopener noreferrer">
          awesome-foundation-model-single-cell-papers
        </a>{' '}
        的单细胞基础模型演化树。三条主干对应上游的三类 scFM，节点颜色对应数据模态。点击实心节点阅读笔记，虚线节点表示笔记待写。
      </p>

      <div className="progress">
        <div className="progress-bar" role="progressbar" aria-valuenow={written} aria-valuemin={0} aria-valuemax={total}>
          <div className="progress-fill" style={{ width: `${(written / total) * 100}%` }} />
        </div>
        <span className="progress-text">
          笔记 <b>{written}</b> / {total}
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
              {g.branch.en}
            </div>
            {g.mods.map((m) => {
              const done = m.nodes.filter((n) => n.note).length
              const active = highlight === m.key
              return (
                <button
                  key={m.key}
                  className={`legend-item ${active ? 'active' : ''}`}
                  onClick={() => setHighlight(active ? null : m.key)}
                  title={`上游分类：${m.mod.upstream}`}
                >
                  <span className="legend-swatch" style={{ background: m.mod.color }} />
                  {m.mod.en}
                  <span className="legend-count">
                    {done}/{m.nodes.length}
                  </span>
                </button>
              )
            })}
          </div>
        ))}
        <div className="legend-group legend-key">
          <span className="legend-chip filled">已有笔记</span>
          <span className="legend-chip dashed">笔记待写</span>
          <span>* 已同行评审</span>
          {upstream.commit && (
            <span className="legend-commit">
              上游 <code>{upstream.commit}</code>
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
