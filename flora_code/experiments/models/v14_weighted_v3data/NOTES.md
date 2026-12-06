# v14 · v12 architecture (ELECTRA + BERT + MiniLM + NB-LR), ALL v3 data with sample weights

Weights: articles before 2023 ×0.1, course links ×3, everything else ×1 (63,634 headlines). Weighted loss for all four
parts (transformers: lr 5e-5, 2 epochs; ELECTRA/BERT on Colab `colab/v14/`, MiniLM/v7 locally).
Scale constants reused from v12 (seen-data score spreads of v14 and v12 parts are within ~10%).

Why: in the 5-fold CV over the course's links (11/09), this data scheme scored 0.854 vs 0.842 for v12's "2024+ only"
(v7 recipe). That yardstick did not reproduce the leaderboard ordering of v10 vs v12, so this is a reasoned try,
not a validated improvement. No clean local test exists for v14: it was trained on every labeled link we have.
