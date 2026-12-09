import { useEffect, useRef, type CSSProperties } from 'react'
import { useLang } from '../lib/i18n'
import { evo, nodesByName, type EvoNode, type Point } from '../lib/catalog'

interface Props {
  selected?: string
  highlightMod: string | null
  onSelect: (name: string | undefined) => void
  onOpenNote: (id: string) => void
}

const [VX, VY, VW, VH] = evo.viewBox
const CHAR_W = 11.2
const LABEL_H = 32

function labelWidth(text: string) {
  return text.length * CHAR_W + 16
}

/** Catmull-Rom 样条 → 三次贝塞尔，返回第 i 段（p[i] → p[i+1]）的 path */
function segmentPath(p: Point[], i: number): string {
  const p0 = p[Math.max(i - 1, 0)]
  const p1 = p[i]
  const p2 = p[i + 1]
  const p3 = p[Math.min(i + 2, p.length - 1)]
  const c1: Point = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6]
  const c2: Point = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6]
  return `M${p1[0]},${p1[1]} C${c1[0]},${c1[1]} ${c2[0]},${c2[1]} ${p2[0]},${p2[1]}`
}

/** 主干在高度 y 处的 x（主干点按 y 递减排列） */
function trunkX(trunk: Point[], y: number): number {
  if (y >= trunk[0][1]) return trunk[0][0]
  for (let i = 0; i < trunk.length - 1; i++) {
    const [x1, y1] = trunk[i]
    const [x2, y2] = trunk[i + 1]
    if (y <= y1 && y >= y2) return x1 + ((x2 - x1) * (y1 - y)) / (y1 - y2 || 1)
  }
  return trunk[trunk.length - 1][0]
}

function twigPath(n: EvoNode): string {
  const branch = evo.branches[evo.modalities[n.mod].branch]
  const ay = n.ay ?? n.y + 45
  const tx = trunkX(branch.trunk, ay)
  const ey = n.y + LABEL_H / 2 + 6
  const dx = n.x - tx
  return `M${tx},${ay} C${tx + dx * 0.65},${ay} ${n.x},${ay - Math.min(12, (ay - ey) / 3)} ${n.x},${ey}`
}

function Trunk({ id }: { id: string }) {
  const { name } = useLang()
  const b = evo.branches[id]
  const pts = b.trunk
  const segs = pts.length - 1
  const top = pts[pts.length - 1]
  const prev = pts[pts.length - 2]
  const topW = b.width * 0.5
  const ang = Math.atan2(top[1] - prev[1], top[0] - prev[0])
  const tip: Point = [top[0] + Math.cos(ang) * topW * 2.4, top[1] + Math.sin(ang) * topW * 2.4]
  const nx = -Math.sin(ang) * topW * 1.25
  const ny = Math.cos(ang) * topW * 1.25
  return (
    <g stroke={b.color} fill="none" strokeLinecap="round">
      {Array.from({ length: segs }, (_, i) => (
        <path key={i} d={segmentPath(pts, i)} strokeWidth={b.width * (1 - (0.5 * i) / segs)} />
      ))}
      <polygon
        points={`${top[0] + nx},${top[1] + ny} ${tip[0]},${tip[1]} ${top[0] - nx},${top[1] - ny}`}
        fill={b.color}
        stroke="none"
      />
      <text
        x={b.label.x}
        y={b.label.y}
        transform={`rotate(${b.label.rotate} ${b.label.x} ${b.label.y})`}
        className="evo-branch-label"
        fill={b.color}
        stroke="none"
      >
        {name(b)}
      </text>
    </g>
  )
}

export function EvoTree({ selected, highlightMod, onSelect, onOpenNote }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const sel = selected ? nodesByName.get(selected) : undefined
  const { t } = useLang()

  // 从侧边栏选中节点时，把它滚动到可视区域
  useEffect(() => {
    if (!sel || !wrapRef.current) return
    const el = wrapRef.current.querySelector<SVGGElement>(`[data-node="${CSS.escape(sel.name)}"]`)
    el?.scrollIntoView({ block: 'center', inline: 'center', behavior: 'smooth' })
  }, [sel])

  const years = Object.entries(evo.axis.years)
  const ax = evo.axis.x

  return (
    <div className="evo-wrap" ref={wrapRef}>
      <div className="evo-canvas">
        <svg
          viewBox={`${VX} ${VY} ${VW} ${VH}`}
          className="evo-svg"
          role="img"
          aria-label={t.siteTitle}
          onClick={(e) => {
            if (e.target === e.currentTarget) onSelect(undefined)
          }}
        >
          <defs>
            {Object.entries(evo.modalities).map(([k, m]) => (
              <marker
                key={k}
                id={`arrow-${k}`}
                viewBox="0 0 10 10"
                refX="6"
                refY="5"
                markerWidth="4"
                markerHeight="4"
                orient="auto-start-reverse"
              >
                <path d="M0,0 L10,5 L0,10 z" fill={m.color} />
              </marker>
            ))}
          </defs>

          {/* 时间轴 */}
          <g className="evo-axis">
            {years.map(([yr, y]) => (
              <line key={`g${yr}`} x1={ax + 40} x2={VX + VW - 10} y1={y} y2={y} className="evo-gridline" />
            ))}
            <line x1={ax} x2={ax} y1={evo.axis.bottom} y2={evo.axis.top + 30} className="evo-axis-line" />
            <polygon
              points={`${ax - 11},${evo.axis.top + 32} ${ax},${evo.axis.top} ${ax + 11},${evo.axis.top + 32}`}
              className="evo-axis-arrow"
            />
            {years.map(([yr, y]) => (
              <g key={yr}>
                <rect x={ax - 38} y={y - 17} width={76} height={34} rx={17} className="evo-year-pill" />
                <text x={ax} y={y + 7} textAnchor="middle" className="evo-year-text">
                  {yr}
                </text>
              </g>
            ))}
          </g>

          {/* 根部 */}
          <path d="M700,1468 Q735,1440 728,1388 L760,1378 Q752,1440 788,1468 Z" className="evo-root" />

          {/* 主干 */}
          {Object.keys(evo.branches).map((id) => (
            <Trunk key={id} id={id} />
          ))}

          {/* 细枝 */}
          <g fill="none" strokeLinecap="round">
            {evo.nodes.map((n) => {
              const dim = highlightMod != null && highlightMod !== n.mod
              return (
                <path
                  key={n.name}
                  d={twigPath(n)}
                  stroke={evo.modalities[n.mod].color}
                  strokeWidth={4}
                  opacity={dim ? 0.15 : 1}
                  markerEnd={`url(#arrow-${n.mod})`}
                />
              )
            })}
          </g>

          {/* 节点 */}
          {evo.nodes.map((n) => {
            const m = evo.modalities[n.mod]
            const text = n.name + (n.peer ? '*' : '')
            const w = labelWidth(text)
            const dim = highlightMod != null && highlightMod !== n.mod
            const isSel = sel?.name === n.name
            const activate = () => (n.note ? onOpenNote(n.note) : onSelect(isSel ? undefined : n.name))
            return (
              <g
                key={n.name}
                data-node={n.name}
                className={`evo-node ${n.note ? 'has-note' : 'no-note'} ${isSel ? 'selected' : ''}`}
                opacity={dim ? 0.18 : 1}
                tabIndex={0}
                role="button"
                aria-label={n.name + (n.note ? t.openNote : t.pendingNote)}
                onClick={activate}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    activate()
                  }
                }}
                style={{ '--mod': m.color } as CSSProperties}
              >
                <title>{n.paper ? `${n.paper.title}\n${n.paper.venue} · ${n.paper.year}` : n.name}</title>
                <rect x={n.x - w / 2} y={n.y - LABEL_H / 2} width={w} height={LABEL_H} rx={5} className="evo-label-bg" />
                <text
                  x={n.x}
                  y={n.y + 7}
                  textAnchor="middle"
                  className="evo-label-text"
                  textLength={text.length * CHAR_W}
                  lengthAdjust="spacingAndGlyphs"
                >
                  {text}
                </text>
              </g>
            )
          })}
        </svg>

        {sel && <NodeCard node={sel} onClose={() => onSelect(undefined)} onOpenNote={onOpenNote} />}
      </div>
    </div>
  )
}

function NodeCard({
  node,
  onClose,
  onOpenNote,
}: {
  node: EvoNode
  onClose: () => void
  onOpenNote: (id: string) => void
}) {
  const { t, name } = useLang()
  const m = evo.modalities[node.mod]
  const b = evo.branches[m.branch]
  const left = ((node.x - VX) / VW) * 100
  const top = ((node.y - VY) / VH) * 100
  const below = top < 55
  return (
    <div
      className={`evo-card ${below ? 'below' : 'above'}`}
      style={{ left: `clamp(170px, ${left}%, calc(100% - 170px))`, top: `${top}%` }}
      role="dialog"
      aria-label={node.name}
    >
      <button className="evo-card-close" onClick={onClose} aria-label={t.close}>
        ×
      </button>
      <div className="evo-card-title">
        <span className="evo-card-dot" style={{ background: m.color }} />
        {node.name}
        {node.peer && <span className="evo-card-peer">peer-reviewed</span>}
      </div>
      <div className="evo-card-mod">
        {name(b)} · {name(m)}
      </div>
      {node.paper ? (
        <>
          <div className="evo-card-paper">{node.paper.title}</div>
          <div className="evo-card-venue">
            {node.paper.venue} · {node.paper.year}
          </div>
          <div className="evo-card-links">
            {Object.entries(node.paper.links).map(([k, url]) => (
              <a key={k} href={url} target="_blank" rel="noopener noreferrer">
                {k} ↗
              </a>
            ))}
            {node.code && (
              <a href={node.code} target="_blank" rel="noopener noreferrer">
                code ↗
              </a>
            )}
          </div>
        </>
      ) : (
        <div className="evo-card-venue">{t.notInUpstream}</div>
      )}
      <div className="evo-card-foot">
        {node.note ? (
          <button className="evo-card-btn" onClick={() => onOpenNote(node.note!)}>
            {t.readNote}
          </button>
        ) : (
          <span className="evo-card-todo">{t.todo}</span>
        )}
      </div>
    </div>
  )
}
