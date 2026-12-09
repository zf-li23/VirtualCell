import { evo, nodeOfNote, type NoteMeta } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'

const STATUS: Record<string, string> = {
  done: '🟢 已完成',
  draft: '🟡 撰写中',
}

export function FrontmatterCard({ note, navigate }: { note: NoteMeta; navigate: (r: Route) => void }) {
  const node = nodeOfNote(note)
  const mod = node ? evo.modalities[node.mod] : undefined
  const branch = mod ? evo.branches[mod.branch] : undefined
  const paper = node?.paper
  return (
    <div className="frontmatter-card">
      {paper ? (
        <div className="fm-row">
          <span className="fm-label">论文</span>
          <span className="fm-value">
            <a href={paper.links.paper ?? note.paper} target="_blank" rel="noopener noreferrer" className="fm-link">
              {paper.title}
            </a>
            <span className="fm-sub">
              {paper.venue} · {paper.year}
            </span>
          </span>
        </div>
      ) : (
        note.paper && (
          <div className="fm-row">
            <span className="fm-label">论文</span>
            <span className="fm-value">
              <a href={note.paper} target="_blank" rel="noopener noreferrer" className="fm-link">
                {note.paper.replace(/^https?:\/\//, '').split('/')[0]}
              </a>
              <span className="fm-sub">上游清单未收录</span>
            </span>
          </div>
        )
      )}
      {node && mod && branch && (
        <div className="fm-row">
          <span className="fm-label">演化树</span>
          <span className="fm-value">
            <button
              className="fm-link fm-link-btn"
              onClick={() => navigate({ kind: 'overview', node: node.name })}
              title="在演化树中定位"
            >
              <span className="fm-swatch" style={{ background: mod.color }} />
              {branch.en} · {mod.en}
            </button>
          </span>
        </div>
      )}
      {note.code && (
        <div className="fm-row">
          <span className="fm-label">代码</span>
          <span className="fm-value">
            <a href={note.code} target="_blank" rel="noopener noreferrer" className="fm-link">
              {note.code.replace(/^https?:\/\//, '')}
            </a>
          </span>
        </div>
      )}
      <div className="fm-row">
        <span className="fm-label">状态</span>
        <span className="fm-value">
          {STATUS[note.status] ?? note.status}
          {note.filled && <span className="fm-sub">{note.filled}</span>}
        </span>
      </div>
    </div>
  )
}
