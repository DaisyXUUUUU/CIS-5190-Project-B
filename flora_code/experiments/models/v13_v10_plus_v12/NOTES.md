# v13 · v10 + v12 combined (two four-model ensembles in one class)

  final = 0.5 × v10_score / 1.130 + 0.5 × v12_score / 1.056   (> 0 → NBC)

- old half = v10 (trained on the original 23k data), leaderboard 0.900
- new half = v12 (same architecture, trained on v3 data 2024-2025), leaderboard 0.906
- On the course's links the two halves correlate 0.98 and disagree on 3% of links; scales = each half's score std there.

One-change test: is averaging two ensembles trained on different data better than either alone?
model.pt 978 MB (not in git; build with `python merge.py` from the v10 and v12 model.pt files).
Inference, 4,800 links on 2 CPU cores: 270 s locally (≈ 450 s per 8,000); backend has run 2.1-2.8x faster
than local, so ≈ 160-215 s expected (limit 420 s).
