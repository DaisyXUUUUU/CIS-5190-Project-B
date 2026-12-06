# v14-lite · v14 without BERT (ELECTRA + MiniLM + NB-LR), same weighted v3 training

  T = (MiniLM/4.97 + ELECTRA/5.39) / 1.97 ;  score = 0.8 T + 0.2 NB-LR/2.91   (> 0 → NBC)   (v11's combination)

One-change test vs v14 (0.9251): does BERT still add anything under the weighted-data scheme?
model.pt 271 MB (vs 489 MB); local inference 74 s per 4,800 links (v14: 134 s).
Build: `python make_lite.py` (drops bert.* from ../v14_weighted_v3data/model.pt).
