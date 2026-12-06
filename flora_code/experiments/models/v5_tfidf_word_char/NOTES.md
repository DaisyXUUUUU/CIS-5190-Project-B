# v5 · hashed word + char TF-IDF -> logistic regression (headline only)

- `preprocess.py`: keeps only the headline (last path segment), lower-cased, split on - / _ / spaces,
  every digit-containing word removed. Same output for full URLs, paths, bare slugs or plain text.
- `model.py`: sklearn HashingVectorizer (stateless) for word 1-2 grams + char_wb 2-5 grams (2^20 buckets each),
  sublinear TF-IDF, L2 norm, logistic regression. Learned state = idf (2^21), weight (2^21), bias, as tensors.
  predict() returns 0 = FoxNews, 1 = NBC.
- `train.py`: `--check` runs the temporal holdout; plain run trains on all of data/train_full.csv
  (23,021 headlines after dropping duplicates and <3-word headlines), C = 10, class_weight balanced.

| check | result |
|---|---|
| temporal holdout (train < 2025, val 2025+ balanced) | 0.8219 (baseline 0.775) |
| train acc, final model | 0.947 |
| eval_project_b.py on 8,000 links | 2.0 s total |
| model.pt | 16.8 MB |
