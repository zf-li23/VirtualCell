# docs-viewer 开发指南

> VirtualCell 笔记浏览器 — React 19 + TypeScript + Vite

---

## 快速开始

```bash
cd docs-viewer
npm install       # 安装依赖（已有 node_modules 可跳过）
npm run dev       # 启动开发服务器 (http://localhost:5173/VirtualCell/)
```

## 构建

```bash
npm run build     # 类型检查 + Vite 构建 → dist/
npm run preview   # 预览构建产物
npm run lint      # ESLint 检查
```

## 数据从哪里来

网站不手写任何笔记/论文配置，全部来自 `src/generated/catalog.json`，由 `scripts/sync.py` 生成：

- `evo`：演化树（主干、时间轴、模态、85 个节点；每个节点附带上游论文信息和对应笔记 id），源头是 `scripts/evo_tree.json`
- `notes`：笔记索引（路径、状态、对应节点、代码仓库）

修改笔记或 `evo_tree.json` 后运行 `npm run sync`（等价于 `python3 ../scripts/sync.py`）。笔记正文在运行时通过 `public/notes` 软链接按需 `fetch`。

## 目录结构

```
docs-viewer/
├── public/notes -> ../../notes      # 笔记正文（symlink）
├── scripts/sync-notes.mjs           # 不支持 symlink 的环境下复制笔记
└── src/
    ├── App.tsx                      # 布局 + 路由分发
    ├── generated/catalog.json       # ⚠️ 自动生成
    ├── lib/catalog.ts               # 类型与索引（分支 → 模态 → 节点分组、按 id/名称查找）
    ├── hooks/
    │   ├── useRoute.ts              # URL ⇄ 路由：?note=<id> / ?node=<节点名>
    │   └── useNoteContent.ts        # 按需加载笔记正文（带缓存）
    └── components/
        ├── EvoTree.tsx              # 演化树 SVG：主干（Catmull-Rom 平滑 + 渐细）、细枝、节点、论文卡片
        ├── Overview.tsx             # 总览：简介 + 进度 + 演化树 + 图例（点击模态高亮）
        ├── Sidebar.tsx              # 分支 → 模态 → 节点，标注待写
        ├── NoteViewer.tsx           # 笔记阅读（元信息卡 + Markdown + 目录）
        ├── FrontmatterCard.tsx      # 论文 / 演化树位置 / 代码 / 状态
        └── Markdown.tsx  TableOfContents.tsx
```

## 交互约定

- 实心节点 = 已有笔记，点击直接打开笔记；虚线节点 = 待写，点击弹出论文卡片（`?node=` 可分享）
- 侧边栏点击待写节点 → 回到总览并在树上定位该节点
- 图例中点击某个模态 → 其他节点淡化

## 技术栈

| 用途 | 选型 |
|------|------|
| 框架 | React 19 |
| 语言 | TypeScript ~6.0 |
| 构建 | Vite 8 |
| Markdown | react-markdown + remark-gfm |
| 代码高亮 | rehype-highlight (highlight.js) |
| 样式 | 纯 CSS (CSS 变量 + 暗色模式) |

## 注意事项

- 笔记内容通过 `fetch(BASE_URL + 'notes/...')` 加载，依赖 `public/notes` symlink（CI 中由 `scripts/sync-notes.mjs` 复制）
- 演化树坐标沿用原图像素坐标（viewBox 见 `evo_tree.json`），手机上树在容器内横向滚动
- 路由基于 URL 查询参数 + `history.pushState`，支持前进/后退和深度链接
