# FoxSay · Project B final model (v15) — code

Team FoxSay (Group 645090). Task: tell Fox News from NBC News using only the headline words of an article link.
Final model **v15**: leaderboard accuracy **0.9256** on 8,000 links (baseline 0.755), 186 s inference, 737 MB.

## The model

Five parts, all trained on the same weighted data:

| part | what it is | held-out accuracy* |
|---|---|---|
| MiniLM-L6 | small transformer (22M parameters), fine-tuned | 0.894 / 0.897 |
| ELECTRA-base | transformer (110M), fine-tuned | 0.901 / 0.909 |
| BERT-base (uncased) | transformer (110M), fine-tuned | 0.898 / 0.906 |
| RoBERTa-base | transformer (125M), own byte-level BPE tokenizer, fine-tuned | 0.895 / 0.896 |
| NB-LR | naive-Bayes-weighted logistic regression on hashed word 1-2 + char 2-5 grams, + 5 style features | 0.867 / 0.874 |
| **ensemble** | `0.8 * (sum of standardized transformer scores) / 3.92 + 0.2 * NB-LR / 2.91 > 0 → NBC` | **0.911 / 0.917** |

\* on two held-out sets of scraped 2025 headlines (val_2025 / val_late), with copies of each part trained without them.
The four transformers agree strongly with each other (score correlation 0.93–0.96); NB-LR differs more (0.83–0.85),
which is why it helps despite its 0.2 weight. See `scales/compute_scales.py`.

The leaderboard has no `transformers` library, so all four encoders and both tokenizers (WordPiece, byte-level BPE)
are implemented in pure PyTorch / Python in `submission/model.py`, with the vocabularies embedded (zlib + base64).
Checked against Hugging Face: identical token ids, encoder outputs within 4e-6. Transformer weights are stored in fp16.

## Pipeline (run in this order)

| step | script | where | time | output |
|---|---|---|---|---|
| 1 | `1_make_data.py [train_full_v3.csv]` | CPU | seconds | `data/train_v15_weighted.csv` |
| 2 | `2_train_nblr.py` | CPU | ~30 s | `parts/nblr.pt` |
| 3 | `3_train_transformer.py minilm\|electra\|bert` | GPU (Colab T4) | ~5 / 10 / 10 min | `parts/<name>.pt` |
| 4 | `4_train_roberta.py` | GPU (Colab T4) | ~10 min | `parts/roberta.pt` |
| 5 | `5_build_model.py [--check ref.pt]` | CPU | ~1 min | `submission/model.pt` |
| 6 | course evaluator (below) | CPU | ~4 min | accuracy, timing |

Steps 3–4 need a GPU (we used a Colab T4); put the four resulting `.pt` files into `parts/`. Step 6:

```
python eval_project_b.py --model submission/model.py --preprocess submission/preprocess.py \
    --weights submission/model.pt --csv url_train.csv
```

**Submit** `submission/model.py`, `submission/preprocess.py`, `submission/model.pt`.

### Data and training details
- Data: `train_full_v3.csv` = 4,800 course links + 59,312 scraped links (three crawl rounds). Each link → lower-cased
  headline words: last path segment, split on `-`/`_`, words containing a digit removed. This equals the leaderboard's
  `_hide_answers` transformation (checked on all 68,069 links: identical). Headlines < 3 words and repeated
  (headline, label) pairs dropped → 63,634 rows.
- Sample weights: course links ×3 (closest to the test set), links from before 2023 ×0.1, rest ×1.
- Transformers: mean pooling + linear head, 2 epochs, batch 32, AdamW (lr 5e-5, RoBERTa 3e-5; head lr 1e-3;
  weight decay 0.01), 6% warmup + linear decay, gradient clipping 1.0, class-balanced × sample-weighted cross-entropy,
  fp16 autocast on GPU, seed 0.
- NB-LR: C = 0.05, class-balanced, sample-weighted.
- Ensemble constants: each part's score standard deviation on the held-out sets (`scales/compute_scales.py`).

## What was verified (11/18)
- Step 1 reproduces the training file v15 was trained on, row for row (63,634 rows, identical).
- Step 2 reproduces v15's NB-LR weights bit for bit.
- Step 5 on the original trained parts reproduces the submitted `model.pt`: 705/705 tensors identical.
- Steps 3–4 were smoke-tested (tiny data, CPU) including the Hugging Face checks. A full GPU rerun gives an
  equivalent but not bit-identical model (GPU nondeterminism); expect the same accuracy within ~0.5 pt.
- `scales/compute_scales.py` reproduces the ensemble constants (SCALE_SUM 3.91 vs 3.92 used: no effect).

## Files
```
1_make_data.py  2_train_nblr.py  3_train_transformer.py  4_train_roberta.py  5_build_model.py
submission/  model.py, preprocess.py (+ model.pt after step 5)
lib/         build.py + model_template.py (convert a pretrained BERT-family model to our implementation),
             roberta_model.py (RoBERTa encoder + BPE tokenizer for training)
scales/      compute_scales.py + held-out scores and labels
data/, parts/  generated
```
Pretrained models: `sentence-transformers/all-MiniLM-L6-v2`, `google/electra-base-discriminator`,
`google-bert/bert-base-uncased`, `FacebookAI/roberta-base` (downloaded by steps 3–4).
Requirements: Python 3.10+, torch, numpy, scipy, scikit-learn; steps 3–4 also `transformers`, `safetensors`,
`huggingface_hub`. The submission itself needs only torch, numpy, scipy, scikit-learn.

