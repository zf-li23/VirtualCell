import { useRoute } from './hooks/useRoute'
import { notesById, sectionTitle } from './lib/catalog'
import { Sidebar } from './components/Sidebar'
import { NoteViewer } from './components/NoteViewer'
import { SectionView } from './components/SectionView'
import { Overview } from './components/Overview'
import './App.css'

export default function App() {
  const { route, navigate } = useRoute()
  const note = route.kind === 'note' ? notesById.get(route.id) : undefined

  let title = '总览'
  let badge: string | null = null
  if (route.kind === 'section') title = sectionTitle(route.path)
  if (note) {
    title = note.title
    badge = sectionTitle(note.section)
  }

  return (
    <div className="app">
      <Sidebar route={route} navigate={navigate} />
      <main className="main">
        <header className="main-header">
          <h2>{title}</h2>
          {badge && note && (
            <button className="badge" onClick={() => navigate({ kind: 'section', path: note.section })}>
              {badge}
            </button>
          )}
        </header>
        {note ? (
          <NoteViewer key={note.id} note={note} navigate={navigate} />
        ) : route.kind === 'section' ? (
          <div className="content-scroll">
            <SectionView key={route.path} path={route.path} focus={route.focus} navigate={navigate} />
          </div>
        ) : (
          <div className="content-scroll">
            <Overview navigate={navigate} />
          </div>
        )}
      </main>
    </div>
  )
}
