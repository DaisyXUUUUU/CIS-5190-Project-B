# v4 · baseline model + leaderboard-format preprocess + our 23k crawl

- `model.py`: official baseline (hashed words -> EmbeddingBag -> MLP), unchanged.
- `preprocess.py`: the team's version = baseline + drop every word containing a digit. The team's notes say this
  matches the leaderboard input: only the last path segment (headline), no website, section or article ID.
- Data: `data/train_full.csv` (23,277 links = original 4,800 + 18,477 scraped from Fox/NBC sitemaps).
- Recipe unchanged: 80/20 split, 5 epochs, Adam lr 1e-3, seed 42. Script val acc 0.763.

Why: if test inputs are headline-only, v1's section/ID features never exist at test time, which explains
v1 (0.656) < baseline (0.755). Headline-only + more varied data is the direction.

Simulations (headline-only format) could not reproduce leaderboard scores on any local set, so only the
leaderboard can rank v3 vs v4.
