# v7 · NB-LR + headline style features

v6 (NB-LR on hashed word 1-2 + char_wb 2-5 grams, C = 0.05) plus 5 standardized style features with their own LR
weights. Style weights learned on all data (positive = NBC, negative = Fox):

| feature | weight |
|---|---|
| word count / 10 | -1.08 (longer -> Fox) |
| contains "s" (possessive) | +0.38 |
| share of function words | +0.32 |
| mean word length | -0.21 |
| contains live / updates | ~0 |

Two temporal holdouts (round 5): A = val 2025+, B = val 2024 H2.

| model | A | B | mean |
|---|---|---|---|
| v6 | 0.8314 | 0.8139 | 0.8226 |
| **v7** | **0.8372** | **0.8179** | **0.8276** |

Rejected in rounds 4-5: char 2-6 (better on A, worse on B -> noise), word trigrams, smoothing alpha,
recency weighting (+0.1-0.2, noise), fastText-style neural bag (0.767 after 4 epochs, too weak to ensemble).
