import { labGroups, type LabGroup } from '../config/researchGroups'
import { techLineage, type TechNode } from '../config/techLineage'
import { entries, entriesBySection, notes, notesById, notesBySection, tree, upstream } from '../lib/catalog'
import type { Route } from '../hooks/useRoute'
import { LearningRoadmap } from './Roadmap'

interface OverviewProps {
  navigate: (r: Route) => void
}

export function Overview({ navigate }: OverviewProps) {
  const onNavigate = (id: string) => navigate({ kind: 'note', id })
  const linked = notes.filter((n) => n.entry != null).length
  const done = notes.filter((n) => n.status === 'done').length
  const coverage = ((linked / entries.length) * 100).toFixed(1)

  return (
    <div className="overview">
      {/* ===== ① 统计总览 ===== */}
      <section className="overview-section">
        <p className="overview-section-desc">
          本站是{' '}
          <a href={upstream.url} target="_blank" rel="noopener noreferrer">
            awesome-foundation-model-single-cell-papers
          </a>{' '}
          的配套学习笔记：论文清单与分类完全跟随上游
          {upstream.commit && (
            <>
              （同步于 <code>{upstream.commit}</code>）
            </>
          )}
          ，在其基础上为重点论文撰写中文深度笔记。
        </p>
        <div className="stats-grid">
          <div className="stat-card">
            <span className="stat-value">{entries.length}</span>
            <span className="stat-label">上游论文</span>
          </div>
          <div className="stat-card">
            <span className="stat-value">{notes.length}</span>
            <span className="stat-label">笔记（{done} 篇已完成）</span>
          </div>
          <div className="stat-card">
            <span className="stat-value">{coverage}%</span>
            <span className="stat-label">笔记覆盖率</span>
          </div>
          <div className="stat-card">
            <span className="stat-value">{tree.length}</span>
            <span className="stat-label">一级分类</span>
          </div>
        </div>
      </section>

      {/* ===== 分类覆盖 ===== */}
      <section className="overview-section">
        <h2 className="overview-section-title">🗂️ 分类与笔记覆盖</h2>
        <p className="overview-section-desc">分类结构与上游一致。数字为「笔记数 / 论文数」，点击进入该分类的论文列表。</p>
        <div className="coverage-grid">
          {tree.map((top) => {
            const total = top.sections.reduce((a, s) => a + (entriesBySection.get(s.path)?.length ?? 0), 0)
            const nn = top.sections.reduce((a, s) => a + (notesBySection.get(s.path)?.length ?? 0), 0)
            return (
              <div key={top.slug} className="coverage-card">
                <div className="coverage-card-header">
                  <h4>{top.zh}</h4>
                  <span className="coverage-count">
                    {nn} / {total}
                  </span>
                </div>
                <div className="coverage-card-en">{top.en}</div>
                <div className="coverage-items">
                  {top.sections.map((sec) => {
                    const t = entriesBySection.get(sec.path)?.length ?? 0
                    const n = notesBySection.get(sec.path)?.length ?? 0
                    return (
                      <button
                        key={sec.path}
                        className="category-pill"
                        onClick={() => navigate({ kind: 'section', path: sec.path })}
                      >
                        {sec.path === top.slug ? '全部论文' : sec.zh}
                        <span className="category-pill-count">
                          {n} / {t}
                        </span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )
          })}
        </div>
      </section>

      {/* ===== ② 技术谱系总览 ===== */}
      <section className="overview-section">
        <h2 className="overview-section-title">🧬 技术谱系总览</h2>
        <p className="overview-section-desc">
          按架构路线组织的模型技术家族。点击模型名可跳转到对应笔记。
        </p>
        <div className="lineage-grid">
          {techLineage.map((tree) => (
            <LineageCard key={tree.name} tree={tree} onNavigate={onNavigate} />
          ))}
        </div>
      </section>

      {/* ===== ③ 课题组关联 ===== */}
      <section className="overview-section">
        <h2 className="overview-section-title">🏫 课题组关联</h2>
        <p className="overview-section-desc">
          同一课题组或机构发布的系列工作，反映了连贯的技术路线与研究积累。
        </p>
        <div className="lab-grid">
          {labGroups.map((group) => (
            <LabCard key={group.name} group={group} onNavigate={onNavigate} />
          ))}
        </div>
      </section>

      {/* ===== ④ 继承关系拓扑 ===== */}
      <section className="overview-section">
        <h2 className="overview-section-title">🔗 继承关系拓扑</h2>
        <p className="overview-section-desc">
          模型之间的直接继承、扩展和演进关系。
        </p>
        <div className="inheritance-list">
          <InheritanceItem from="scGPT" to="scGPT-spatial" desc="空间转录组扩展" />
          <InheritanceItem from="scPRINT" to="scPRINT-2" desc="下一代架构 + lamin.ai 集成" />
          <InheritanceItem from="xTrimoGene" to="scFoundation" desc="非对称 AE → Performer 线性注意力" />
          <InheritanceItem from="Tahoe-100M" to="Tahoe-x1" desc="10B → 30B 参数规模扩展" />
          <InheritanceItem from="scGPT" to="scMulan" desc="GPT 架构 → 多任务生成式" />
          <InheritanceItem from="scPoli" to="CPA" desc="cVAE → 加性解耦扰动预测" />
          <InheritanceItem from="scBERT" to="Geneformer" desc="BERT 架构 → Rank Encoding 改进" />
          <InheritanceItem from="scPEFT" to="多个 scFM" desc="参数高效微调框架，适用于各类基础模型" />
        </div>
      </section>

      {/* ===== ⑤ 交互式学习路线图 ===== */}
      <section className="overview-section">
        <h2 className="overview-section-title">🧭 交互式学习路线图</h2>
        <p className="overview-section-desc">
          按技术路线组织的学习路径。勾选已学习的笔记追踪进度，数据保存在本地浏览器中。
        </p>
        <LearningRoadmap onNavigate={onNavigate} />
      </section>
    </div>
  )
}

/* ===== 子组件 ===== */

function LineageCard({ tree, onNavigate }: { tree: TechNode; onNavigate: (id: string) => void }) {
  return (
    <div className="lineage-card">
      <div className="lineage-card-header">
        <h4>{tree.name}</h4>
        {tree.description && <span className="lineage-desc">{tree.description}</span>}
      </div>
      <div className="lineage-items">
        {tree.children?.map((child) => {
          const noteId = child.noteId && notesById.has(child.noteId) ? child.noteId : undefined
          return noteId ? (
            <button
              key={noteId}
              className="lineage-item"
              onClick={() => onNavigate(noteId)}
            >
              <span className="lineage-item-name">{child.name}</span>
              {child.description && (
                <span className="lineage-item-desc">{child.description}</span>
              )}
            </button>
          ) : (
            <div key={child.name} className="lineage-item lineage-item-placeholder">
              <span className="lineage-item-name">{child.name}</span>
              {child.description && (
                <span className="lineage-item-desc">{child.description}</span>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

function LabCard({ group, onNavigate }: { group: LabGroup; onNavigate: (id: string) => void }) {
  return (
    <div className="lab-card">
      <h4 className="lab-card-name">{group.name}</h4>
      <div className="lab-card-members">
        {group.members.map((id) => {
          const meta = notesById.get(id)
          return meta ? (
            <button key={id} className="lab-member" onClick={() => onNavigate(id)}>
              {meta.title}
            </button>
          ) : null
        })}
      </div>
    </div>
  )
}

function InheritanceItem({ from, to, desc }: { from: string; to: string; desc: string }) {
  return (
    <div className="inheritance-item">
      <span className="inheritance-from">{from}</span>
      <span className="inheritance-arrow">→</span>
      <span className="inheritance-to">{to}</span>
      <span className="inheritance-desc">{desc}</span>
    </div>
  )
}
