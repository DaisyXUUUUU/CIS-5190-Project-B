# v3 · official baseline retrained on old + new links

`model.py` and `preprocess.py` are byte-for-byte the official baseline (v0). Only change: trained on
`data/url_train_combined.csv` (8,995 links) instead of the original 4,800. Same recipe as the baseline
script: 80/20 split, 5 epochs, Adam lr 1e-3, seed 42.

Why: v1/v1b/v1c/v2 (hashed n-gram LR, fit to 100% train acc) all scored 0.64-0.69 on the leaderboard,
below the baseline's 0.755, regardless of features or data. The baseline is the only recipe proven on
the hidden test, so change one thing at a time starting from it.

Local: baseline-script val acc 0.844 (its own 80/20 split of the combined data).
