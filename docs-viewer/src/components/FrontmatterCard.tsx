import { entryOfNote, sectionTitle, type NoteMeta } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'

const STATUS: Record<string, string> = {
  done: '🟢 已完成',
  draft: '🟡 撰写中',
}

function host(url: string) {
  return url.replace(/^https?:\/\//, '').split('/')[0]
}

export function FrontmatterCard({ note, navigate }: { note: NoteMeta; navigate: (r: Route) => void }) {
  const entry = entryOfNote(note)
  return (
    <div className="frontmatter-card">
      {entry ? (
        <div className="fm-row">
          <span className="fm-label">论文</span>
          <span className="fm-value">
            <a href={entry.links.paper ?? note.paper} target="_blank" rel="noopener noreferrer" className="fm-link">
              {entry.title}
            </a>
            <span className="fm-sub">
              {entry.venue} · {entry.year}
            </span>
          </span>
        </div>
      ) : (
        note.paper && (
          <div className="fm-row">
            <span className="fm-label">论文</span>
            <span className="fm-value">
              <a href={note.paper} target="_blank" rel="noopener noreferrer" className="fm-link">
                {host(note.paper)}
              </a>
              <span className="fm-sub">上游清单未收录</span>
            </span>
          </div>
        )
      )}
      <div className="fm-row">
        <span className="fm-label">分类</span>
        <span className="fm-value">
          <button className="fm-link fm-link-btn" onClick={() => navigate({ kind: 'section', path: note.section })}>
            {sectionTitle(note.section)}
          </button>
        </span>
      </div>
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
