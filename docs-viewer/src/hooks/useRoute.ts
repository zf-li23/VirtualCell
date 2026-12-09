import { useCallback, useEffect, useState } from 'react'
import { nodesByName, notesById } from '../lib/catalog'

export type Route =
  | { kind: 'overview'; node?: string } // node：在演化树上选中的节点
  | { kind: 'note'; id: string }

function parse(): Route {
  const p = new URLSearchParams(window.location.search)
  const note = p.get('note')
  if (note && notesById.has(note)) return { kind: 'note', id: note }
  const node = p.get('node')
  return { kind: 'overview', node: node && nodesByName.has(node) ? node : undefined }
}

function toUrl(r: Route): string {
  const url = new URL(window.location.href)
  url.search = ''
  url.hash = ''
  if (r.kind === 'note') url.searchParams.set('note', r.id)
  if (r.kind === 'overview' && r.node) url.searchParams.set('node', r.node)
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

  const navigate = useCallback((r: Route, replace = false) => {
    if (replace) window.history.replaceState(null, '', toUrl(r))
    else window.history.pushState(null, '', toUrl(r))
    setRoute(r)
  }, [])

  return { route, navigate }
}
