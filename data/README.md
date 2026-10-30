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

---

# 爬取新链接

```
python data/scrape.py --site fox
python data/scrape.py --site nbc
```
默认抓 2023-01 到 2025-12、每个网站最多 10000 条。两个网站的参数已经按 2026-10-30 试跑的结果设好了：Fox 只看前 50 页文章 sitemap、每页取 250 条；NBC 每个月度 sitemap（文章、视频、图集）取 200 条。想先小规模试跑，可以加 `--max-requests 5`。

只需要 Python 标准库，不用装额外的包。输出在 `data/scraped/`：
- `fox_urls.csv` / `nbc_urls.csv`：爬到的完整 URL，以及 sitemap 给出的日期 `lastmod` 和来源 sitemap。
- `*.log`：每一次请求的时间、地址和状态码，写报告时用来统计请求次数和日期范围。
- `*.done`：已经读完的 sitemap，用于中断后续跑。

跑完会打印各栏目的链接数和几条随机样例，方便检查。

参数：`--start` / `--end` 控制保留的月份范围；`--delay` 是请求间隔（默认 1.5 秒）；`--max-urls` / `--max-requests` 是上限；`--max-page` 跳过页码大于 N 的 sitemap（Fox 的文章 sitemap 按页码从新到旧排列，第 11 页是 2025 年 8 月、第 26 页是 2024 年 2 月，所以 2023–2025 年大约在前 50 页）；`--per-sitemap` 是每个 sitemap 最多保留的链接数（在 sitemap 内随机抽样），配合随机顺序，让链接分散在不同时间段。中断后重新运行同一条命令，会从上次的位置继续。

## 爬虫说明（写报告用）
- 只读取 `robots.txt` 和其中列出的 XML sitemap，不访问文章页面；遵守 `Disallow` 规则。
- 每次请求间隔 1.5 秒并加随机抖动；遇到错误或 HTTP 429 时指数退避重试。
- 日期不在范围内的 sitemap 和链接会被跳过；标签页、作者页、栏目页会被过滤掉。
- 按测试规则清洗后标题为空的链接（如 Fox 的 `/video/6312345678`）会被丢掉；Fox 的视频 sitemap 整个跳过。NBC 的视频链接带标题词（原数据里有 773 条），所以保留。
- 去重和与 `url_train.csv` 合并是下一步，这个脚本只负责收集链接。

---

# 新数据画像 + 合并去重 + 最终数据画像

`data/merge_and_profile.ipynb`，在第一格里改好路径后从头运行即可（需要 pandas、numpy、matplotlib）：
- `URL_TRAIN`：`url_train.csv` 的路径
- `SCRAPED`：`scraped/fox_urls.csv`、`scraped/nbc_urls.csv` 的路径
- `OUT`：最终数据集保存位置，默认 `train_full.csv`

内容分三部分：
1. **新数据画像**：各来源条数、标题长度、短标题和视频数量、栏目分布、按月分布、最有区分度的词。
2. **合并去重**：`url_train.csv` 全部保留、顺序不变；新数据依次去掉非 Fox/NBC 或空标题的链接、与原数据或彼此 URL 重复的链接、清洗后标题与原数据或彼此重复的链接，每一步剩多少条都会列出来。
3. **最终数据画像**：同样的统计和图，再加上原数据和新数据的对比表。

输出的 `train_full.csv` 有三列：`url`、`origin`（provided / scraped）、`lastmod`，可以直接交给 `prepare_data` / `train.py`。
