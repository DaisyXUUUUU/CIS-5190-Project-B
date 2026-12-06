# v1 · HashNGram-LR

**Val acc 0.9937** (80/20 split, seed 0). `model.pt` here is trained on all 4,800 rows and is the one to submit.

## What it does
- `preprocess.py`: strips the website name, keeps the lower-cased path (`/politics/some-headline`). One input per CSV row, order kept.
- `model.py`: turns each path into tokens, hashes them into 2^18 fixed buckets (zlib.crc32), log-scales and L2-normalizes, then one linear layer -> "FoxNews" / "NBC".
  - word unigrams + bigrams
  - character 3/4/5-grams
  - section tokens (first segment, first two segments), path depth
  - format cues: rcna/ncna ID suffix, word-count bin, has-digit
- `train.py`: full-batch Adam (lr 0.5, 60 epochs, tiny L2), deduplicates paths before splitting.

## Why hashing
The leaderboard loads model.pt as a state_dict and silently skips tensors whose shape doesn't match.
A fixed hash space keeps every parameter's shape fixed at `__init__`, so no vocabulary needs saving.

## Known weakness
Most of the accuracy comes from URL format (NBC = /select/ + ID). On NBC news links outside /select/
it gets 20/22; it misclassified /sports/super-bowl and /politics/first-democratic-debate-2020-election.
