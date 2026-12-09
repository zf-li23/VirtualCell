import { evo, nodeOfNote, type NoteMeta } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'
import { useLang } from '../lib/i18n'

export function FrontmatterCard({ note, navigate }: { note: NoteMeta; navigate: (r: Route) => void }) {
  const node = nodeOfNote(note)
  const mod = node ? evo.modalities[node.mod] : undefined
  const branch = mod ? evo.branches[mod.branch] : undefined
  const paper = node?.paper
  const { t, name } = useLang()
  return (
    <div className="frontmatter-card">
      {paper && (
        <div className="fm-row">
          <span className="fm-label">{t.paper}</span>
          <span className="fm-value">
            <a href={paper.links.paper ?? Object.values(paper.links)[0]} target="_blank" rel="noopener noreferrer" className="fm-link">
              {paper.title}
            </a>
            <span className="fm-sub">
              {paper.venue} · {paper.year}
            </span>
          </span>
        </div>
      )}
      {node && mod && branch && (
        <div className="fm-row">
          <span className="fm-label">{t.tree}</span>
          <span className="fm-value">
            <button
              className="fm-link fm-link-btn"
              onClick={() => navigate({ kind: 'overview', node: node.name })}
              title={t.locate}
            >
              <span className="fm-swatch" style={{ background: mod.color }} />
              {name(branch)} · {name(mod)}
            </button>
          </span>
        </div>
      )}
      {node?.code && (
        <div className="fm-row">
          <span className="fm-label">{t.code}</span>
          <span className="fm-value">
            <a href={node.code} target="_blank" rel="noopener noreferrer" className="fm-link">
              {node.code.replace(/^https?:\/\//, '')}
            </a>
          </span>
        </div>
      )}
      <div className="fm-row">
        <span className="fm-label">{t.status}</span>
        <span className="fm-value">
          {note.status === 'done' ? t.done : note.status === 'draft' ? t.draft : note.status}
          {note.filled && <span className="fm-sub">{note.filled}</span>}
        </span>
      </div>
    </div>
  )
}
