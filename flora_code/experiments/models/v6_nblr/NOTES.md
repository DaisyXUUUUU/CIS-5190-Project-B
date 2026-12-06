# v6 · NB-LR on hashed word 1-2 + char_wb 2-5 grams (headline only)

- `preprocess.py`: same as v5 (headline words only, digit-words removed).
- `model.py`: binary hashed features (2^21) . weight + bias. Training scales each feature by its naive-Bayes
  log-count ratio r and fits LR (C = 0.05, balanced); r and the LR weights collapse into one vector.
- Temporal holdout 0.8314 (v5: 0.8219, baseline: 0.7747). model.pt 8.4 MB, 8,000 links in ~1 s.

Experiments behind it (temporal holdout, val n = 4,768, so +/-0.6 pts is noise), scripts in `eval/experiments/`:
- Round 1: LR over feature sets x C all land 0.80-0.824; linear SVM 0.815-0.821; ComplementNB 0.64-0.74;
  NB-LR 0.80-0.830 (best at small C).
- Round 2: NB-LR 0.830-0.831 for C in 0.02-0.15 (stable). Ensembles with LR / baseline MLP: no gain.
  Learning curve (v5 LR): 4.4k 0.778, 8.9k 0.797, 13.3k 0.810, 17.7k 0.822, still rising -> more data is the
  biggest lever left.
- Round 3: GloVe 100d mean vectors alone 0.70 (LR) / 0.77 (MLP); added to NB-LR 0.828-0.833, no real gain.
