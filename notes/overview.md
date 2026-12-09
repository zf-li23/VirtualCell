# 📗 notes

笔记目录与上游 [awesome-foundation-model-single-cell-papers](https://github.com/OmicsML/awesome-foundation-model-single-cell-papers) 的分类一一对应（映射见 [../scripts/taxonomy.json](../scripts/taxonomy.json)）：

```
notes/<一级分类>/<二级分类>/<笔记 id>/README.md     # 如 scfm/unimodal-scrna/scgpt/
notes/<一级分类>/<笔记 id>/README.md                # 无二级分类时，如 surveys/
```

- 新建笔记：`python scripts/new_note.py <模型名或关键词>`（自动选择目录，基于 [_template.md](_template.md)）
- 修改后：`python scripts/sync.py`（更新网站数据与 [REPO_MAP.md](../REPO_MAP.md)，并检查问题）
- frontmatter 约定见根目录 [README.md](../README.md#-写笔记)
