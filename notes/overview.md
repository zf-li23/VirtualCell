# 📗 notes

只收录上游演化树（`figs/evo_tree.png`）上 85 个模型的笔记，目录按节点模态对应的上游分类存放：

```
notes/scfm/<分类>/<笔记 id>/README.md     # 如 scfm/unimodal-scrna/scgpt/
```

- 新建：`python scripts/new_note.py <节点名>`（基于 [_template.md](_template.md)，自动选目录、填论文信息）
- 待写清单：[../PLAN.md](../PLAN.md) 或 `python scripts/new_note.py --todo`
- 修改后：`python scripts/sync.py`
