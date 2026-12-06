# v11 · ELECTRA + MiniLM + NB-LR, all trained on v3 data (2024-2025 + course links)

  T = (MiniLM/4.97 + ELECTRA/5.39) / 1.97 ;  score = 0.8 T + 0.2 NB-LR/2.91   (> 0 → NBC)

Training data: `data/train_full_v3.csv` (our crawl, 64,112 links) restricted to 2024-2025 articles plus the
course's 4,800 links → 42,200 headlines. Links from 2021-2023 lowered accuracy on 2025 validation data, so dropped.
ELECTRA and MiniLM: lr 5e-5, 2 epochs (settings from the 11/03 grid). ELECTRA trained on Colab (`colab/v3/`).

Validation sets (`eval/v3/val_2025.csv` 6,000 random 2025 headlines; `val_late.csv` 3,000 from 2025-10+, both 50/50),
held out from every training run:
| model (v3 data) | 2025 | late | mean |
|---|---|---|---|
| v7 NB-LR | 0.867 | 0.874 | 0.871 |
| MiniLM | 0.894 | 0.897 | 0.896 |
| BERT | 0.898 | 0.906 | 0.902 |
| ELECTRA | 0.901 | 0.909 | 0.905 |
| v11-lite (MiniLM + v7) | 0.898 | 0.906 | 0.902 |
| **v11 (ELECTRA + MiniLM + v7)** | **0.907** | **0.915** | **0.911** |
| + BERT (4 models) | 0.908 | 0.912 | 0.910 |
BERT adds nothing on v3 data, so it is left out (271 MB instead of 489 MB, ~2x faster).
Same validation sets, MiniLM: old data 0.842 / 0.849 → v3 2024+ 0.894 / 0.897.

model.pt is not in git; build it with `python merge.py`.
