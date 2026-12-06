# v1c · HashNGram-LR on the headline slug only, integer output

Same hashed word + char 3-5 gram logistic regression as v1, but features come only from the
LAST path segment (the headline slug), with rcna/ncna IDs stripped. No section, depth or ID-format
tokens, so the model can't use the "/select/ + ID = NBC" shortcut. Sees the same text as the baseline.
Returns 0/1 (0 = FoxNews, 1 = NBC).

Why: test whether v1's leaderboard drop comes from over-relying on URL format.
Local val (80/20, seed 0): 0.9802.
