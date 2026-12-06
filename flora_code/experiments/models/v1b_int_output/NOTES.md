# v1b · HashNGram-LR, integer output

Identical to v1 (same features, same weights recipe). Only change: `predict()` returns 0/1
(0 = FoxNews, 1 = NBC) instead of the strings "FoxNews"/"NBC".

Why: v1 scored 0.656 on the leaderboard (below baseline 0.755) while scoring 0.994 locally.
The evaluator compares string predictions to the backend's label strings directly, but tries both
0/1 mappings for integer predictions. If v1b scores much higher than v1, the cause was label names.

Local val (80/20, seed 0): 0.9937.
