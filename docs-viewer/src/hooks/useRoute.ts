import { useCallback, useEffect, useState } from 'react'
import { notesById, sectionsByPath } from '../lib/catalog'

export type Route =
  | { kind: 'overview' }
  | { kind: 'section'; path: string; focus?: number }
  | { kind: 'note'; id: string }

function parse(): Route {
  const p = new URLSearchParams(window.location.search)
  const note = p.get('note')
  if (note && notesById.has(note)) return { kind: 'note', id: note }
  const section = p.get('section')
  if (section && sectionsByPath.has(section)) {
    const focus = Number(p.get('paper'))
    return { kind: 'section', path: section, focus: Number.isFinite(focus) && p.has('paper') ? focus : undefined }
  }
  return { kind: 'overview' }
}

function toUrl(r: Route): string {
  const url = new URL(window.location.href)
  url.search = ''
  url.hash = ''
  if (r.kind === 'note') url.searchParams.set('note', r.id)
  if (r.kind === 'section') {
    url.searchParams.set('section', r.path)
    if (r.focus != null) url.searchParams.set('paper', String(r.focus))
  }
  return url.toString()
}

/** URL ⇄ 路由状态同步，支持浏览器前进/后退 */
export function useRoute() {
  const [route, setRoute] = useState<Route>(parse)

  useEffect(() => {
    const onPop = () => setRoute(parse())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const navigate = useCallback((r: Route) => {
    window.history.pushState(null, '', toUrl(r))
    setRoute(r)
  }, [])

  return { route, navigate }
}
