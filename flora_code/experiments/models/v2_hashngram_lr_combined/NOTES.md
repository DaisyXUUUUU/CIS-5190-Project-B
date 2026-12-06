# v2 · HashNGram-LR trained on old + new links

Same model as v1b (hashed word + char 3-5 grams + section/ID tokens -> logistic regression,
predict() returns 0 = FoxNews, 1 = NBC). Only the training data changed:
`data/url_train_combined.csv` = original url_train.csv + our updated crawl (8,995 unique links).

Why: in the original data 94% of NBC links were /select/ shopping articles; in the new crawl only 18% are,
with NBC news sections (now, politics, nightly-news, news, slideshow, meet-the-press, world...).

Local check (train on old + 80% of new-only links, test on the other 20% of new-only links):
| model | train old only | train old+new |
|---|---|---|
| v0 baseline | 0.583 | 0.734 |
| v1 | 0.774 | 0.995 |
These local numbers are inflated (templated links land on both sides of a random split) and did NOT match
the leaderboard ordering for the old-data models, so only the leaderboard score is trustworthy.

`model.pt` is trained on all 8,995 links.
