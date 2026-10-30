# 数据流程（Project B）

所有标题清洗都调用 `tfidf_lr/preprocess.py` 里的 `_slug_to_text`，规则和 leaderboard 测试输入一致：只保留链接最后一段，去掉网站名、栏目，以及所有含数字的词。

**`url_train.csv` 永远不修改。** 下面所有输出文件都保留完整 URL，可以直接交给 `prepare_data` / `train.py` 读取。

| 步骤 | 命令 | 输出 |
|---|---|---|
| 1. 原始数据拆特征 | `python data/features.py` | `data/features/url_train_features.csv`：每条 URL 一行，含标签、栏目、清洗后标题、词数、重复标记 |
| 2. 原始数据 EDA | `python data/eda.py` | `data/eda/provided/`（summary.txt、headline_length.png、sections.png） |
| 3. 爬取新链接（在本地电脑运行） | `python data/scrape_sitemaps.py --site fox --start 2023-01 --end 2025-12`，NBC 把 `--site` 换成 `nbc` | `data/scraped/<site>_urls.csv` + 请求日志 `.log` |
| 4. 新链接去重 + 合并 | `python data/build_dataset.py --balance` | `data/scraped_new.csv`（只含新链接，按 URL 和清洗后标题与 url_train 及彼此去重）；`data/train_full.csv`（4800 条原始数据 + 新链接） |
| 5. 新数据 EDA | `python data/eda.py --csv data/scraped_new.csv --outdir data/eda/scraped` | `data/eda/scraped/` |
| 6. 验证新数据是否有用 | `cd tfidf_lr && python train.py --csv ../data/train_full.csv --cv` | 和只用 `url_train.csv` 的 CV 结果对比 |

## url_train.csv 的发现（步骤 1–2）
- 共 4800 条链接，FoxNews 2372 / NBC 2428，没有重复 URL。
- 清洗后有 130 条标题重复（没有标签冲突），去重后剩 4670 个不同标题。原文件中这些行仍保留，需要时在训练阶段去重。
- 60 条标题只有 ≤ 2 个词（如 `calendar`、`slideshow`）。
- Fox 标题更长：平均 10.7 个词，NBC 为 7.7 个。
- 773 条 `/video/` 链接全部来自 NBC。两家的栏目分布差别很大（NBC：select、now、nightly-news、slideshow；Fox：us、media、entertainment、live-news）。测试时栏目会被去掉，但爬取的数据最好在栏目构成上与原数据大致接近。

## 爬虫说明（写报告用）
- 只读取 `robots.txt` 和其中列出的 XML sitemap，不访问文章页面；遵守 `Disallow` 规则。
- 每次请求间隔 1.5 秒并加随机抖动；遇到错误或 HTTP 429 时指数退避重试。
- 日期不在 `--start` / `--end` 范围内的 sitemap 和链接会被跳过；标签页、作者页、栏目页会被过滤掉。
- 每次请求的时间和状态都记录在 `<out>.log` 中，方便在报告里写请求次数和日期范围。中断后重新运行会从上次的位置继续。
