# Model V1: TF-IDF + logistic regression (leaderboard 0.818)

Our first leaderboard submission. Hashed word 1-2-grams and character 2-5-grams of the headline words,
sublinear TF-IDF, logistic regression (C = 10), trained on the 4,800 provided links only.

```bash
python train.py --cv            # 5-fold CV about 0.80, writes model.pt (16 MB)
```

Then from the top folder, with the course evaluator `eval_project_b.py` (not included) copied there:

```bash
python eval_project_b.py --model ziyue_code/model_v1_tfidf_lr/model.py \
    --preprocess ziyue_code/model_v1_tfidf_lr/preprocess.py \
    --weights ziyue_code/model_v1_tfidf_lr/model.pt --csv ziyue_code/data/url_train.csv
```

(The evaluator score on `url_train.csv` is high because the model was trained on it; the leaderboard
score on unseen links was 0.818.)
