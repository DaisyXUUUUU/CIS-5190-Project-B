# v16 · the V5 recipe (RoBERTa-base + NB-SVM, stacked), retrained on ALL data incl. the 942-link holdout

Experiments on the 942-link holdout (20% of the course links, md5 rule from data_split.py; 34 holdout headlines that
also appear among the other course links after digit removal, e.g. templated "... us house district results" pages, were removed from training). Colab `colab/v16/`, one change at a time:

| RoBERTa recipe (lr 2e-5, standard head) | RoBERTa alone | + NB-SVM stacked |
|---|---|---|
| a: pre-2023 x0.3 (V5), 3 epochs | 0.889 | **0.901** |
| b: pre-2023 x0.1, course links x3 (our v14), 3 epochs | 0.893 | 0.897 |
| a, 5 epochs | 0.885 | 0.891 |

Statistical part (same holdout): NB-SVM a 0.849 / b 0.857; our v7 NB-LR+style a 0.857 / b 0.856 → all within noise.
Our fixed 0.8/0.2 combination was 0.5-1 pt below V5's learned stacking.
Conclusion: none of the three changes beat the V5 recipe. Final = the V5 recipe (a, 3 epochs) trained on all 64,045 rows,
including the 942 holdout links; stacking weights from the holdout run: A=0.5179 (RoBERTa), B=0.4559 (NB-SVM), C=-0.1085.
No clean local test of the final model (it has seen every labeled link).
