# v11-lite · MiniLM + NB-LR (v9 architecture) retrained on v3 data, 2024+ only

Same code as v9; only the training data changed: `data/train_full_v3.csv` restricted to articles from 2024-2025
plus the course's 4,800 links (42,200 headlines after dedup / <3-word filter). Older links (2021-2023) are dropped:
they lowered accuracy on 2025 validation data.

Data choice (v7 recipe, fixed validation sets VAL-2025 = 6,000 random 2025 headlines, VAL-LATE = 3,000 from 2025-10+):
| training data | VAL-2025 | VAL-LATE |
|---|---|---|
| old train_full | 0.810 | 0.791 |
| v3 all, equal weight | 0.850 | 0.843 |
| v3, pre-2023 weight 0.1 | 0.860 | 0.855 |
| **v3, 2024-2025 only** | **0.867** | **0.874** |
| v3, 2025 only | 0.860 | 0.878 |
Graded per-year weights were all within noise of "2024-2025 only".

Confirmed with MiniLM: old data 0.842 / 0.849 -> v3 2024+ 0.894 / 0.897.
Ensemble on the same validation sets: v7 0.867 / 0.874, MiniLM 0.894 / 0.897, **0.6 MiniLM + 0.4 v7: 0.898 / 0.906**.
Scales 4.97 / 2.91 = score std on the validation sets. model.pt 54 MB (MiniLM fp16); 4,800 links in ~11 s.
