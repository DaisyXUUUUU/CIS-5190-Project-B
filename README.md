# FoxSay: Fox News vs. NBC News from the headline in a link

CIS 4190/5190 Applied Machine Learning, Fall 2026, final project, Track B (news source classification).
Team FoxSay (Gradescope group 645090): Zheng Lyu, Ziyue (Daisy) Xu, Flora He.

Final leaderboard accuracy: **0.9256** (model V7; course baseline 0.755).
Dataset on Hugging Face: https://huggingface.co/datasets/DaisyXu526/fox-nbc-headlines

## Where each part of the report lives

| Report part | Folder | Author |
|---|---|---|
| Section 2, data collection and curation (scrapers, cleaning, `train_full_v3.csv`, validation split) | `ziyue_code/data/` | Ziyue Xu |
| V0 baseline, V2, V3, V4, V6 and every intermediate version | `flora_code/experiments/models/` | Flora He |
| V1, TF-IDF + logistic regression (leaderboard 0.818) | `ziyue_code/model_v1_tfidf_lr/` | Ziyue Xu |
| V5, RoBERTa-base + NB-SVM stacking (leaderboard 0.92475) | `ziyue_code/model_v5/` | Ziyue Xu |
| **V7, final model** (4 transformers + NB-LR, leaderboard 0.9256): full pipeline and submitted `model.py` / `preprocess.py` | `flora_code/final_code/` | Flora He |
| Validation splits, comparison and ablation experiments, sentiment exploration | `flora_code/experiments/eval/` | Flora He |
| Figure 1 (leaderboard line chart) | `flora_code/experiments/report/` | Flora He |
| Exploratory part 1: word choice and URL/headline structure | `zheng_code/` | Zheng Lyu |
| Exploratory part 2: temporal drift (separate 2018-2025 dataset) | `ziyue_code/drift/` | Ziyue Xu |
| Live demo used in the video | `flora_code/final_code/demo.ipynb` | Flora He |

Each folder has its own README with details. `flora_code/experiments/` is kept as a record of every version we
tried; those scripts refer to intermediate files from our working folders and are not meant to be rerun as is.
Everything needed to rebuild the final model is in `flora_code/final_code/`.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

The submitted models need only `torch`, `numpy`, `scipy` and `scikit-learn` (no `transformers`: the encoders and
tokenizers are reimplemented in plain PyTorch). Fine-tuning the transformers (V5, V7) also needs `transformers`
and a GPU (we used a Colab T4 for V7 and an Apple M-series GPU for V5).

## Evaluate the final model

Model weights are not in this folder because of their size (`model.pt` is 737 MB for V7, about 250 MB for V5).
Rebuild them with the steps in `flora_code/final_code/README.md` (the first step takes the dataset path):

```bash
cd flora_code/final_code
python 1_make_data.py ../../ziyue_code/data/train_full_v3.csv
python 2_train_nblr.py
python 3_train_transformer.py minilm      # then electra, bert (GPU)
python 4_train_roberta.py                 # GPU
python 5_build_model.py
```

Then run the course's local evaluator `eval_project_b.py` (provided with the assignment, not included here;
put a copy in this folder):

```bash
python eval_project_b.py --model flora_code/final_code/submission/model.py \
    --preprocess flora_code/final_code/submission/preprocess.py \
    --weights flora_code/final_code/submission/model.pt \
    --csv ziyue_code/data/url_train.csv
```

The quick check that needs no GPU is V1 (about 10 seconds; the second command also uses `eval_project_b.py`):

```bash
cd ziyue_code/model_v1_tfidf_lr && python train.py --cv && cd ../..
python eval_project_b.py --model ziyue_code/model_v1_tfidf_lr/model.py \
    --preprocess ziyue_code/model_v1_tfidf_lr/preprocess.py \
    --weights ziyue_code/model_v1_tfidf_lr/model.pt --csv ziyue_code/data/url_train.csv
```

## Exploratory analysis

```bash
python zheng_code/02_word_choice.py      # also 01, 03, 04; figures go to zheng_code/figures/
```

The drift notebook is `ziyue_code/drift/drift_analysis.ipynb` (run it from its own folder).

## Data in this folder

- `ziyue_code/data/url_train.csv`: the 4,800 links provided by the course, unchanged.
- `ziyue_code/data/train_full_v3.csv`: final training set, 64,112 links (provided + 59,312 scraped).
- `ziyue_code/data/scraping/scraped*/`: raw scraper output and request logs.
- `ziyue_code/drift/drift_dataset.csv`: 24,000 links used only for the drift analysis.
