# v15 · v14 + RoBERTa-base (five parts: MiniLM + ELECTRA + BERT + RoBERTa + NB-LR)

v14's four parts unchanged. Added RoBERTa-base (own byte-level BPE tokenizer + encoder in pure PyTorch, checked against
Hugging Face: identical token ids on 63,642 headlines, encoder max diff < 3e-6), fine-tuned on Colab (`colab/v15/`) on the
same weighted v3 data as v14 (lr 3e-5, 2 epochs, weighted loss).

Validation (models trained on 2024+ holdout split, scored on val_2025 / val_late):
- RoBERTa alone 0.895 / 0.896 (ELECTRA 0.901 / 0.909, BERT 0.898 / 0.906, MiniLM 0.894 / 0.897)
- v14-style ensemble 0.9080 / 0.9123 -> with RoBERTa 0.9107 / 0.9163 (fixed 79, broke 51 across both sets)
- RoBERTa's mistakes overlap less with the others (54-62%) than ELECTRA's and BERT's overlap with each other (63-64%)

Scales: RoBERTa 5.76 (its std on the val sets), SCALE_SUM 3.92 (std of the 4-model sum on the val sets, 2.95 * 1.33).
Caveat: the val sets over-predicted the v3-data gain before; here only a model is added (same data), so the comparison is
fairer, but still not a clean test of the final model.

Local eval (url_train.csv, 4,800 rows, seen data): v14 0.9667 in 155 s, v15 0.9671 in 239 s.
Leaderboard v14 took 122.6 s -> v15 expected ~190 s. Size 737 MB.
