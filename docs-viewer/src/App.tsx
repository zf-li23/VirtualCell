import { useRoute } from './hooks/useRoute'
import { evo, nodeOfNote, notesById } from './lib/catalog'
import { Sidebar } from './components/Sidebar'
import { NoteViewer } from './components/NoteViewer'
import { Overview } from './components/Overview'
import './App.css'

export default function App() {
  const { route, navigate } = useRoute()
  const note = route.kind === 'note' ? notesById.get(route.id) : undefined
  const node = note ? nodeOfNote(note) : undefined
  const mod = node ? evo.modalities[node.mod] : undefined

  return (
    <div className="app">
      <Sidebar route={route} navigate={navigate} />
      <main className="main">
        <header className="main-header">
          <h2>{note ? note.title : '单细胞基础模型演化树'}</h2>
          {note && node && mod && (
            <button
              className="badge"
              style={{ background: mod.color }}
              onClick={() => navigate({ kind: 'overview', node: node.name })}
              title="在演化树中定位"
            >
              {mod.en}
            </button>
          )}
        </header>
        {note ? (
          <NoteViewer key={note.id} note={note} navigate={navigate} />
        ) : (
          <div className="content-scroll">
            <Overview selected={route.kind === 'overview' ? route.node : undefined} navigate={navigate} />
          </div>
        )}
      </main>
    </div>
  )
}
