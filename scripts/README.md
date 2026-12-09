# scripts — 笔记工具

只依赖 Python 标准库（3.10+）。

| 文件 | 用途 |
|------|------|
| `taxonomy.json` | 上游 README 标题 → 本地目录 slug → 中文名。**分类的唯一定义处**；上游新增分类时在此补充。 |
| `vclib.py` | 公共库：解析上游清单、扫描笔记、按 `paper` 链接匹配上游条目。 |
| `sync.py` | 生成 `docs-viewer/src/generated/catalog.json` 与 `REPO_MAP.md`，并校验笔记。 |
| `new_note.py` | 为上游清单中的论文创建笔记，自动放到对应分类目录。 |

## 常用命令

```bash
python scripts/sync.py              # 生成数据 + 打印问题
python scripts/sync.py --check      # 有问题时退出码非 0（CI 使用）
python scripts/sync.py --fix        # 上游调整分类后，自动 git mv 笔记

python scripts/new_note.py scGPT                    # 模型名精确匹配或标题关键词
python scripts/new_note.py perturbation --list      # 列出所有候选
python scripts/new_note.py perturbation --list --pick 5 --id my-id
python scripts/new_note.py --example                # 打印 JSON 字段示例
python scripts/new_note.py --json data/x.json       # 从 JSON 生成完整笔记
```

## 约定

- 笔记路径：`notes/<分类>/<id>/README.md`，`<分类>` 是 `taxonomy.json` 中的 path（如 `scfm/unimodal-scrna`、`surveys`）。
- `id` 即目录名，全站唯一，也用于网站 URL（`?note=<id>`），改名会使旧链接失效。
- frontmatter 的 `paper` 必须是上游条目里的链接，`sync.py` 靠它匹配；上游没有的论文加 `upstream: false`。
- `status`: `draft`（撰写中）或 `done`（已完成，会检查模板残留）。
