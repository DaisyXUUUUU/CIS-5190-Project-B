# Model V5: RoBERTa-base + NB-SVM with stacking (leaderboard 0.92475)

The V5 model in the report (Phase 3). The leaderboard submission is `model.py`, `preprocess.py` and `model.pt`.
The trained weights (`model.pt`, about 250 MB) are not included; the scripts below rebuild them.

## Model

- **RoBERTa-base, fine-tuned for 5 epochs** on the cleaned headlines (lr 2e-5, batch 32, linear warm-up 6%).
  The leaderboard backend has no `transformers`, so `model.py` reimplements the encoder and the byte-level BPE
  tokenizer in plain PyTorch; `build_model.py` checks it against Hugging Face (identical token ids, scores within ~1e-3).
- **NB-SVM:** binary hashed word 1–2-grams and character 2–5-grams, scaled by the naive-Bayes log-count ratio,
  then logistic regression.
- **Stacking:** a logistic regression on the validation set with the two scores as inputs; score > 0 → NBC.

## Data

`../data/train_full_v3.csv` (64,112 links). Validation = the 942 provided links with `MD5(url) mod 5 == 0`
(see `data_split.py`); it is never trained on and is used only to pick the epoch and fit the stacking weights.
Links dated before 2023 (2021–2022) get sample weight 0.3, all others 1.0.

## How to run (inside `model_v5/`)

1. NB-SVM (CPU, a few minutes), writes `linear.npz`:
   ```bash
   python3 train_linear.py --data ../data/train_full_v3.csv --cv
   ```
2. RoBERTa (GPU or Apple MPS), writes `roberta_ft/` and `roberta_holdout.npz`:
   ```bash
   python3 train_roberta.py --data ../data/train_full_v3.csv --epochs 5
   ```
3. Stacking and packaging, writes `model.pt` and embeds the tokenizer into `model.py`:
   ```bash
   python3 build_model.py
   ```

Training needs `torch`, `transformers`, `scikit-learn`, `numpy`, `pandas`; `model.py` itself only needs `torch` and `numpy`.

| File | Purpose |
|---|---|
| `preprocess.py` | submission: link → cleaned headline (`prepare_data`) |
| `model.py` | submission: pure-PyTorch RoBERTa + NB-SVM + stacking (tokenizer embedded) |
| `data_split.py` | shared by the training scripts: loading, sample weights, validation split |
| `train_linear.py`, `train_roberta.py`, `build_model.py` | the three training steps above |

RoBERTa validation accuracy by epoch in our run: 0.859, 0.876, 0.879, 0.890, 0.895 (epoch 5 kept).
