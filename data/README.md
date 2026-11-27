# 数据（Project B）

**`url_train.csv` 永远不修改。** 新数据只做过滤，然后和原数据合并。

```
data/
├── data_profile.ipynb      ← 数据分析 + 合并去重
└── new-data/
    ├── scrape.py           ← 爬取新链接
    ├── scrape_more.py      ← 查漏补缺（第二轮，不改动已有数据）
    ├── scraped/            ← 爬取结果（运行 scrape.py 后生成）
    └── scraped_more/       ← 补爬结果（运行 scrape_more.py 后生成）
```

清洗规则和 `tfidf_lr/preprocess.py` 里的 `_slug_to_text` 一致，也就是 leaderboard 测试输入的规则：只保留链接最后一段，去掉网站名、栏目，以及所有含数字的词。

## 第一步：爬取新链接（new-data/scrape.py）

在 `new-data/` 文件夹里运行：
```
python3 scrape.py --site fox
python3 scrape.py --site nbc
```
默认抓 2023-01 到 2025-12、每个网站最多 10000 条。两个网站的参数已经按 2026-10-30 试跑的结果设好了：Fox 只看前 50 页文章 sitemap、每页取 250 条；NBC 每个月度 sitemap（文章、视频、图集）取 200 条。想先小规模试跑，可以加 `--max-requests 5`。

只需要 Python 标准库。输出在 `new-data/scraped/`：
- `fox_urls.csv` / `nbc_urls.csv`：爬到的完整 URL，以及 sitemap 给出的日期 `lastmod` 和来源 sitemap。
- `*.log`：每一次请求的时间、地址和状态码，写报告时用来统计请求次数和日期范围。
- `*.done`：已经读完的 sitemap，用于中断后续跑。

参数：`--start` / `--end` 控制保留的月份范围；`--delay` 是请求间隔（默认 1.5 秒）；`--max-urls` / `--max-requests` 是上限；`--max-page` 跳过页码大于 N 的 sitemap（Fox 的文章 sitemap 按页码从新到旧排列，第 11 页是 2025 年 8 月、第 26 页是 2024 年 2 月，所以 2023–2025 年大约在前 50 页）；`--per-sitemap` 是每个 sitemap 最多保留的链接数（在 sitemap 内随机抽样），配合随机顺序，让链接分散在不同时间段。中断后重新运行同一条命令，会从上次的位置继续。

### 爬虫说明（写报告用）
- 只读取 `robots.txt` 和其中列出的 XML sitemap，不访问文章页面；遵守 `Disallow` 规则。
- 每次请求间隔 1.5 秒并加随机抖动；遇到错误或 HTTP 429 时指数退避重试。
- 日期不在范围内的 sitemap 和链接会被跳过；标签页、作者页、栏目页会被过滤掉。
- 按测试规则清洗后标题为空的链接（如 Fox 的 `/video/6312345678`）会被丢掉；Fox 的视频 sitemap 整个跳过。NBC 的视频链接带标题词（原数据里有 773 条），所以保留。
- 2026-10-30 的最终运行：Fox 9231 条（61 个请求），NBC 10009 条（56 个请求）。

## 第一步（补充）：查漏补缺（new-data/scrape_more.py）

第一轮每个 sitemap 只抽 200–250 条，到 10000 条就停了，所以还有不少没读到。`scrape_more.py` 只补这些缺口，**不会改动** `scraped/`、`train_full.csv`、`url_train.csv`，只读取它们来跳过已有的 URL 和已有的清洗后标题。在 `new-data/` 里运行：
```
python3 scrape_more.py --site nbc --max-requests 5   # 先试跑
python3 scrape_more.py --site nbc
python3 scrape_more.py --site fox
```
- 先读第一轮没读过的 sitemap：NBC 大约 30 个没读到的月度 sitemap；Fox 第 51–80 页（大约 2021–2022 年，只有把 `--start` 设得更早才会用到）。默认范围是 2023-01 到 2025-12：2026-11-09 测过，加入 2021–2022 年的链接会让 url_train 上的交叉验证准确率下降（NB-LR，0.837 → 0.815），而 2023–2025 年的链接能提升（0.837 → 0.841）。
- 再重新读第一轮读过的 sitemap，从中多取一些没抽到的链接。加 `--no-reread` 可以跳过这一步。
- `--prefer` 里的栏目在每个 sitemap 里有一份单独的名额。这些栏目在第一轮数据里比原数据少很多：NBC 默认 `select,slideshow,world`（第一轮占 0.9% / 0% / 0.8%，原数据占 9.1% / 4.2% / 3.1%），Fox 默认 `live-news`（0.7% 对 2.5%）。
- NBC 的视频 sitemap 每个只取 40 条（`--video-per-sitemap`）。第一轮里视频已经偏多（占 NBC 的 41%，原数据是 34%），一个视频 sitemap 又有约 1000 条，不限制的话补到的会几乎全是视频。
- 想再跑一轮、从已经读过的 sitemap 里多取链接，就加 `--ignore-done`，例如只补 2025 年：`python3 scrape_more.py --site nbc --start 2025-01 --per-sitemap 1000 --video-per-sitemap 100 --ignore-done`。已有的链接照样会跳过。
- 输出在 `new-data/scraped_more/`，格式和 `scraped/` 一样。中断后重新运行同一条命令会接着跑。

## 第二步：数据分析 + 合并去重（data_profile.ipynb）

`url_train.csv` 放在 notebook 同一文件夹（或上一级），从头运行即可（需要 pandas、numpy、matplotlib）。路径在第一格里可以改。

- **Part 1 原数据**：`url_train.csv` 的重复、短标题、标签冲突统计，标题长度、栏目分布、最有区分度的词。
- **Part 2 新数据**：先去重，再分析。去重规则依次是：只保留 Fox/NBC 且清洗后标题不为空；URL 与原数据或彼此重复的去掉；清洗后标题与原数据或彼此重复的去掉。每一步剩多少条都会列出来。然后画新数据的画像（多一张按月分布图）。
- **Part 3 完整数据集**：原数据 + 去重后的新数据，保存为 `train_full.csv`（三列：`url`、`origin`、`lastmod`，可以直接交给 `prepare_data` / `train.py`），再画整个数据集的画像，并对比原数据和新数据。
- **总表**：原数据 / 新数据 / 总数据的统计值放在一张表里（条数、来源占比、标题长度、短标题、视频、词表大小、日期范围等），同时保存为 `dataset_summary.csv`。

## 原数据的主要发现
- 共 4800 条链接，FoxNews 2372 / NBC 2428，没有重复 URL。
- 清洗后有 130 条标题重复（没有标签冲突），共 4670 个不同标题。
- 60 条标题只有 ≤ 2 个词（如 `calendar`、`slideshow`），大多是 NBC 的购物导购页。
- Fox 标题更长：平均 10.7 个词，NBC 为 7.6 个。
- NBC 约三分之一是 `/video/` 链接，Fox 没有。两家的栏目分布差别很大（NBC：select、now、nightly-news、slideshow；Fox：us、media、entertainment、live-news）。

## 探索部分：时间漂移专用数据集（drift/scrape_drift.py）

这是一个**全新的、独立的**数据集，只用于探索部分的时间漂移研究，不和 `url_train.csv`、`train_full*.csv`、`scraped/`、`scraped_more/` 混在一起，也不会改动它们。

为什么要重新爬：`train_full_v3.csv`（leaderboard 模型的训练数据）只覆盖 2021–2025 年，老师给的 4,800 条没有日期，而且各年数量很不均衡（2025 年约占一半，每年 Fox / NBC 的数量也不一样），没法干净地单独研究时间的影响。这个数据集覆盖 2018–2025 年，两个网站都有日期，每个（年份 × 网站）格子数量相同，每个月也取同样多的链接。

日期来源（都来自 sitemap，不需要打开文章页面）：
- NBC：每个月一个 sitemap（`sitemap-2021-03-article.xml`），文件名里的月份就是日期。2026-11-19 检查过已爬的 19,899 条 NBC 链接，sitemap 月份和 `lastmod` 年份全部一致。
- Fox：`?type=articles&page=N`，每页 5000 条，从新到旧排列，日期用 `<lastmod>`。注意 `lastmod` 是最后修改时间，可能比发布时间晚，所以第三步会抽样核对。

在 `drift/` 文件夹里分三步运行（只需要 Python 标准库）：
```
python3 scrape_drift.py collect --site nbc --max-requests 5   # 先试跑
python3 scrape_drift.py collect --site nbc                    # 读完所有月度 sitemap
python3 scrape_drift.py collect --site fox                    # 读 Fox 文章 sitemap，直到早于 --start
python3 scrape_drift.py build --per-year 1500 --old ../../url_train.csv ../train_full_v3.csv
python3 scrape_drift.py verify --n 50                         # 可选：核对日期
```
1. `collect`：把 `--start`～`--end`（默认 2018-01～2025-12）内所有带日期的链接存进"链接池" `drift_raw/<site>_pool.csv`（url, date, month, sitemap），每次请求记在 `.log`，读完的 sitemap 记在 `.done`，中断后重跑同一条命令会接着跑。
2. `build`：不发请求，从两个链接池里按"每个网站每年 `--per-year` 条、平均分到 12 个月"随机抽样，输出 `drift_dataset.csv`，并打印年份 × 网站的数量表。可以随便换参数重跑。
   - 列：`url, source, label (fox=0, nbc=1), year, month, date, section, headline, in_old_data`。`headline` 按 leaderboard 规则清洗（只留最后一段，去掉网站名、栏目和含数字的词）；完整 URL 和日期都保留。
   - 去掉：清洗后少于 `--min-words`（默认 3）个词的标题、同一网站内重复的标题、两个网站都出现的标题（标签有歧义）。
   - `in_old_data`：如果用 `--old` 给了旧数据文件（只读），标出 URL 或标题已经在旧数据里的行。
3. `verify`（可选，写报告用）：每个网站随机打开 `--n` 篇文章页面，读取页面里的 `datePublished`，和 sitemap 日期比较是否同年/同月，结果在 `drift_verify.csv`。

### 爬虫说明（写报告用）
- `collect` 只读 `robots.txt` 和 XML sitemap，遵守 `Disallow`；每次请求前等待 2 秒 + 最多 1 秒随机抖动，出错或 HTTP 429 时指数退避。`verify` 打开文章页面，间隔 3 秒。
- 只读 NBC 的月度文章 sitemap（加 `--nbc-video` 才读视频 sitemap）；Fox 的视频链接没有标题词，不读。这样两边都是文章，研究的是标题用词随时间的变化，而不是"视频链接比例"的变化。
- 预计请求数：NBC 大约每月 1 个（8 年约 100 个），Fox 大约每年 14 页（到 2018 年约 110 页）。

### 时间漂移分析（drift/drift_analysis.ipynb）

把 `drift_dataset.csv` 和 notebook 放在同一个文件夹（`url_train.csv` 在上一级），从头运行即可，大约 1–2 分钟（需要 pandas、numpy、matplotlib、scikit-learn）。图会存到 `drift/figures/`。
- **Part 1 数据漂移**：标题长度、栏目、每年的热词、年份之间的 JS 散度和未登录词比例、Fox/NBC 区分词的变化、URL 写法（虚词）的变化。
- **Part 2 对准确率的影响**：训练年份 × 测试年份矩阵、准确率随年份间隔的曲线、旧数据 vs 新数据（同样大小）、用 `url_train.csv` 检验。
- **Part 3 缓解方法**：新数据有限时，旧数据权重 0 / 0.1 / 0.3 / 0.5 / 1 和按年份衰减的对比。
- 最后一格是关键数字和主要发现，可以直接用于报告。
