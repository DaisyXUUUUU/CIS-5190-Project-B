# 数据分析（Project B）

**`url_train.csv` 永远不修改。** 这里只在它的基础上拆分特征、做统计和可视化。

## 运行

```
python data/analysis.py
```

输出在 `data/analysis/`：
- `url_train_features.csv`：每条 URL 一行（顺序不变，不删行），包含标签 `label`、栏目 `section`、是否视频 `is_video`、清洗后标题 `text`、词数 `n_words`，以及短标题 `short`、空标题 `is_empty`、重复标题 `dup_text` 三个标记。
- `summary.txt`：统计数字、各来源高频词和最有区分度的词。
- `headline_length.png`：两家标题长度分布。
- `sections.png`：两家栏目分布。

清洗规则调用 `tfidf_lr/preprocess.py` 里的 `_slug_to_text`，和 leaderboard 测试输入一致：只保留链接最后一段，去掉网站名、栏目，以及所有含数字的词。

## 主要发现
- 共 4800 条链接，FoxNews 2372 / NBC 2428，没有重复 URL。
- 清洗后有 130 条标题重复（没有标签冲突），共 4670 个不同标题。
- 60 条标题只有 ≤ 2 个词（如 `calendar`、`slideshow`）。
- Fox 标题更长：平均 10.7 个词，NBC 为 7.7 个。
- 773 条 `/video/` 链接全部来自 NBC。两家的栏目分布差别很大（NBC：select、now、nightly-news、slideshow；Fox：us、media、entertainment、live-news）。测试时栏目会被去掉，但爬取新数据时最好让栏目构成与原数据大致接近。
