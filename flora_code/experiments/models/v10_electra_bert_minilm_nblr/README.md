# v10 · News Source Classifier (Fox News vs NBC News)

**Team FoxSay** · CIS 4190/5190 Project B · final model as of 11/03/2026

| | |
|---|---|
| Leaderboard (`url_val16k`, 8,000 links) | **0.900** accuracy (2nd place at submission; official baseline 0.755) |
| Local temporal holdouts | A (articles 2025+): 0.881 · B (2024 H2): 0.859 |
| Inference | 105 s for 8,000 links on the backend CPU (limit: 7 min) |
| `model.pt` | 489 MB (not in git, rebuild with `merge.py`) |
| Libraries at inference | `torch`, `numpy`, `scikit-learn` (+ its dependency `scipy`), Python standard library |

## What it does

Given only the **headline part of a news link** (e.g. `/trump-signs-executive-order`), predict whether
the article is from Fox News (`0`) or NBC News (`1`). The leaderboard removes the website name, the section
and every word containing a digit, so the model is trained on exactly that input.

## How it works

**1. Preprocessing** (`preprocess.py`). Keep the last path segment, lower-case it, split on `-` / `_` /
spaces, and drop every word that contains a digit (article IDs, years):

```
https://www.nbcnews.com/politics/x/biden-signs-bill-rcna12345  ->  "biden signs bill"
/politics/biden-signs-bill                                      ->  "biden signs bill"
/biden-signs-bill                                               ->  "biden signs bill"
```

Every CSV row gives exactly one input, in order. An empty result stays as `""`.

**2. Four models, one `Model` class** (`model.py`)

| Component | Type | Size | What it picks up |
|---|---|---|---|
| MiniLM-L6 (`all-MiniLM-L6-v2`) | fine-tuned transformer | 22M params | meaning, sentence structure |
| ELECTRA-base (`google/electra-base-discriminator`) | fine-tuned transformer | 109M | meaning |
| BERT-base (`bert-base-uncased`) | fine-tuned transformer | 109M | meaning |
| NB-LR (v7) | naive-Bayes-weighted logistic regression | 2M hashed features | word and character n-grams, 5 style features |

The style features are word count, share of function words, mean word length, possessive `s`, and
`live`/`updates`.

**3. Combining the scores.** Each component outputs a score (> 0 means NBC). The three transformer scores
are standardized and averaged, then combined with NB-LR:

```
T     = (MiniLM / 4.48 + ELECTRA / 4.574 + BERT / 5.851) / 2.92
score = 0.8 * T + 0.2 * NB-LR / 2.62          ->  NBC if score > 0, else Fox
```

The scale constants are each score's standard deviation on the temporal holdouts. The transformers agree
with each other closely (correlation 0.92-0.94); NB-LR correlates less (0.85 with MiniLM) and adds information
they miss.

**4. No `transformers` library needed.** The backend does not have it, so `model.py` implements the BERT
encoder and the WordPiece tokenizer in pure PyTorch. The vocabulary is embedded in the file. Checked against
Hugging Face `transformers`: identical token ids, max output difference < 4e-6.

## Training data

`data/train_full.csv`: the course's `url_train.csv` (4,800 links) plus 18,477 links our team collected
from the Fox News and NBC News sitemaps. After removing duplicates and headlines with fewer than 3 words:
**23,021 headlines**.

## Usage

All commands assume the `cis5190` conda environment (`conda activate cis5190`).

### Submit to the leaderboard

Upload the three files from this folder:

| Leaderboard field | File |
|---|---|
| Model state dict | `model.pt` |
| Model class | `model.py` |
| Preprocessing | `preprocess.py` |

Group ID `645090`, alias `FoxSay`.

### Rebuild `model.pt` (it is not in git)

```bash
# needs pretrained/colab_results/electra_full_fp16.pt and bert_full_fp16.pt (Google Drive: 5190_results/)
cd models/v10_electra_bert_minilm_nblr
python merge.py          # should print: fingerprint: -587751.44
```

`merge.py` takes MiniLM and NB-LR from `../v9_minilm_nblr_ensemble/model.pt` and ELECTRA/BERT from the
Colab outputs.

### Evaluate locally (same steps as the backend)

```bash
# from the repo root; any CSV with a "url" column of full links
python eval_project_b.py --model models/v10_electra_bert_minilm_nblr/model.py \
    --preprocess models/v10_electra_bert_minilm_nblr/preprocess.py \
    --csv url_train.csv --weights models/v10_electra_bert_minilm_nblr/model.pt
```

Note: `url_train.csv` is part of the training data, so this checks that the pipeline runs, not how well it
generalizes. For honest numbers use the temporal holdouts (`eval/temporal_holdout.py`, and `--check A/B` in
each training script).

### Predict in Python (e.g. for the video demo)

```python
import torch
from model import Model
from preprocess import headline_text

m = Model()
m.load_state_dict(torch.load("model.pt", map_location="cpu"))
m.eval()
links = ["/trump-signs-executive-order-on-tariffs", "/heat-wave-grips-the-midwest"]
print(m.predict([headline_text(u) for u in links]))   # 0 = Fox News, 1 = NBC News
```

### Retrain the components

| Component | Where | Time |
|---|---|---|
| NB-LR (v7) | `models/v7_nblr_style/`: `python train.py --check` then `python train.py` | ~1 min, CPU |
| MiniLM-L6 | `models/v9_minilm_nblr_ensemble/minilm/`: `python build.py ../../../pretrained/minilm .`, then `python train.py --epochs 2 --out minilm_full.pt`, then `cd .. && python merge.py` | ~10 min, CPU |
| ELECTRA, BERT | `colab/run.py electra|bert` on a Colab T4 GPU | ~30 min each |

Settings found by grid search on both holdouts: transformers use lr 5e-5 (body) / 1e-3 (head), batch 32,
2 epochs, 6% warmup + linear decay, class-balanced loss, mean pooling.

## Limitations

- **Topic as a shortcut.** NBC sports and Fox shopping articles are often misclassified, because the
  training data has far more Fox sports and NBC shopping articles. Rebalancing by topic fixes those groups
  but lowers overall accuracy.
- **Cost.** 105 s and 489 MB versus 10 s and 54 MB for v9 (0.886): 1.4 points of accuracy for about 10x
  the compute. `models/v10lite_electra_minilm_nblr` (no BERT) is a middle option.
- **Data is the bottleneck.** 5x bigger encoders barely beat MiniLM alone, while the learning curve is
  still rising, so more (recent) data should help more than bigger models.

