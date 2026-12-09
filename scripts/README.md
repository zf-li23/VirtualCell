# scripts — 笔记工具

只依赖 Python 标准库（3.10+）。

| 文件 | 用途 |
|------|------|
| `evo_tree.json` | 上游 `figs/evo_tree.png` 的结构化重建（**网站演化树的唯一数据源**）。坐标系与原图一致（1575×1614），节点 `x/y` 为标签中心。 |
| `taxonomy.json` | 上游 README 标题 → 本地目录 slug。解析上游清单需要覆盖其全部分类；上游新增分类时在此补充。 |
| `vclib.py` | 公共库：解析上游清单、匹配演化树节点、扫描笔记。 |
| `sync.py` | 生成 `docs-viewer/src/generated/catalog.json` 与 `REPO_MAP.md`，并校验。 |
| `new_note.py` | 为演化树节点创建笔记。 |

## 常用命令

```bash
python scripts/sync.py                # 生成数据 + 打印问题
python scripts/sync.py --check        # 有问题时退出码非 0（CI 使用）
python scripts/sync.py --fix          # 笔记目录与节点模态不一致时自动 git mv
python scripts/sync.py --accept-tree  # 按上游新图更新 evo_tree.json 后，记录新图哈希

python scripts/new_note.py --todo     # 待写节点
python scripts/new_note.py GenePT     # 建 draft 笔记
python scripts/new_note.py --example  # JSON 字段示例
python scripts/new_note.py --json data/x.json
```

## evo_tree.json 节点字段

| 字段 | 说明 |
|---|---|
| `name` | 节点名（不含 `*`），默认按它与上游条目的模型名（标题冒号前）匹配 |
| `x`, `y` | 标签中心在原图中的像素坐标 |
| `mod` | 模态，见 `modalities`；决定颜色、所属主干和笔记目录 |
| `peer` | 原图带 `*`（已同行评审） |
| `ay` | 可选，细枝在主干上的起点高度（缺省 `y + 45`） |
| `match` | 可选，上游标题前缀；模型名不在标题里时使用（如 UCE、CellLM） |
| `upstream: false` | 上游清单未收录（如 SQUALL） |

## 约定

- 只为演化树上的节点写笔记；`sync.py` 会把不对应任何节点的笔记报为问题。
- 笔记路径 `notes/<分类>/<id>/README.md`，分类由节点模态决定（见 `evo_tree.json` 的 `modalities[].section`）。
- `id` 即目录名，全站唯一，也用于网站 URL（`?note=<id>`）。
- `status`: `draft`（撰写中）或 `done`（已完成，会检查模板残留）。
