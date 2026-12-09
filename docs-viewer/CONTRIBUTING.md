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

- `tree`：分类树（与上游 README 结构一致，定义在 `scripts/taxonomy.json`）
- `entries`：上游清单的全部论文（年份、期刊、标题、链接、对应笔记 id）
- `notes`：本地笔记索引（路径、状态、论文、代码仓库）

修改笔记或同步上游后运行 `npm run sync`（等价于 `python3 ../scripts/sync.py`）。笔记正文在运行时通过 `public/notes` 软链接按需 `fetch`。

## 目录结构

```
docs-viewer/
├── public/notes -> ../../notes      # 笔记正文（symlink）
├── scripts/sync-notes.mjs           # 不支持 symlink 的环境下复制笔记
└── src/
    ├── App.tsx                      # 布局 + 路由分发
    ├── generated/catalog.json       # ⚠️ 自动生成
    ├── lib/catalog.ts               # catalog 类型与索引（按分类分组、按 id 查找、笔记间链接解析）
    ├── hooks/
    │   ├── useRoute.ts              # URL ⇄ 路由：?note=<id> / ?section=<path>[&paper=<index>]
    │   └── useNoteContent.ts        # 按需加载笔记正文（带缓存）
    ├── components/
    │   ├── Sidebar.tsx              # 分类树 + 全局搜索（论文 + 笔记）
    │   ├── SectionView.tsx          # 某分类下的全部上游论文，标出有笔记的条目
    │   ├── NoteViewer.tsx           # 笔记阅读（元信息卡 + Markdown + 目录）
    │   ├── FrontmatterCard.tsx      # 论文 / 分类 / 代码 / 状态
    │   ├── Overview.tsx             # 总览：覆盖率、分类覆盖、技术谱系、课题组、路线图
    │   ├── Markdown.tsx  TableOfContents.tsx  Roadmap.tsx
    └── config/                      # 手工维护的学习内容：技术谱系 / 课题组 / 学习路线（引用笔记 id）
```

## 添加新笔记

```bash
python ../scripts/new_note.py <模型名或关键词>   # 自动建到正确分类并运行 sync
```

如需出现在总览的技术谱系 / 课题组 / 学习路线中，再编辑 `src/config/` 下对应文件。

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
- 分类只在 `scripts/taxonomy.json` 中定义，前端无需改动
- 路由基于 URL 查询参数 + `history.pushState`，支持前进/后退和深度链接
