import { useRoute } from './hooks/useRoute'
import { evo, nodeOfNote, notesById } from './lib/catalog'
import { Sidebar } from './components/Sidebar'
import { NoteViewer } from './components/NoteViewer'
import { Overview } from './components/Overview'
import { setLang, useLang } from './lib/i18n'
import './App.css'

export default function App() {
  const { route, navigate } = useRoute()
  const note = route.kind === 'note' ? notesById.get(route.id) : undefined
  const node = note ? nodeOfNote(note) : undefined
  const mod = node ? evo.modalities[node.mod] : undefined
  const { lang, t, name } = useLang()

  return (
    <div className="app">
      <Sidebar route={route} navigate={navigate} />
      <main className="main">
        <header className="main-header">
          <h2>{note ? note.node : t.siteTitle}</h2>
          {note && node && mod && (
            <button
              className="badge"
              style={{ background: mod.color }}
              onClick={() => navigate({ kind: 'overview', node: node.name })}
              title={t.locate}
            >
              {name(mod)}
            </button>
          )}
          <button className="lang-toggle" onClick={() => setLang(lang === 'en' ? 'zh' : 'en')}>
            {t.switchTo}
          </button>
        </header>
        {note ? (
          <NoteViewer key={`${note.id}-${lang}`} note={note} navigate={navigate} />
        ) : (
          <div className="content-scroll">
            <Overview selected={route.kind === 'overview' ? route.node : undefined} navigate={navigate} />
          </div>
        )}
      </main>
    </div>
  )
}
