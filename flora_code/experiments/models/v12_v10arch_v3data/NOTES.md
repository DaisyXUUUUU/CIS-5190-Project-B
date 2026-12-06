# v12 · v10 architecture (ELECTRA + BERT + MiniLM + NB-LR) retrained on v3 data (2024-2025 + course links)

  T = (MiniLM/4.97 + ELECTRA/5.39 + BERT/5.70) / 2.95 ;  score = 0.8 T + 0.2 NB-LR/2.91   (> 0 → NBC)

Purpose: a one-change test. v10 (old data, 4 models) scored 0.900; v11 (v3 data, BERT dropped) scored 0.9004.
v11 changed two things at once, so v12 keeps v10's exact architecture and only swaps in the v3-trained weights:
- v12 > 0.900  -> the v3 data helps; dropping BERT was the mistake
- v12 ≈ 0.900  -> the v3 data does not help on the leaderboard's test set
Weights: v11's MiniLM / ELECTRA / v7 plus BERT trained on Colab (`bert_v3_full_fp16.pt`). model.pt 489 MB.
