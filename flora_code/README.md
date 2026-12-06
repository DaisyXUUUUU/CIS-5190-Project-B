# FoxSay: Fox News vs. NBC News headline classifier

CIS 4190/5190 Final Project (Track B). Team FoxSay (Group 645090): Zheng Lyu, Ziyue (Daisy) Xu, Flora He.
Final leaderboard accuracy: 0.9256 (V7).

Model weights (`model.pt`, 737 MB) and data files are not included because of their size.
The dataset is on Hugging Face: https://huggingface.co/datasets/DaisyXu526/fox-nbc-headlines

## Folders

| Folder | Contents |
|---|---|
| `final_code/` | Clean pipeline that rebuilds the final model V7 (see `final_code/README.md`) |
| `final_code/submission/` | `model.py` and `preprocess.py` submitted to the leaderboard |
| `final_code/demo.ipynb` | Demo used in the video: runs V7 on new links step by step |
| `final_code/scales/` | Score standardization and per-class metrics (Section 4.2) |
| `experiments/models/` | Every version we built, with notes |
| `experiments/colab/` | Scripts used to fine-tune the transformers (run on a Colab T4 GPU) |
| `experiments/eval/` | Validation splits, comparison experiments, error analysis, sentiment exploration |
| `experiments/report/` | Script for Figure 1 |

## Report versions → code folders

| Report | Folder | Leaderboard |
|---|---|---|
| V0 | `experiments/models/v0_baseline` | 0.755 |
| V2 | `experiments/models/v5_tfidf_word_char` | 0.846 |
| V3 | `experiments/models/v7_nblr_style` | 0.857 |
| V4 | `experiments/models/v10_electra_bert_minilm_nblr` | 0.900 |
| V6 | `experiments/models/v14_weighted_v3data` | 0.9251 |
| V7 (final) | `experiments/models/v15_v14_plus_roberta` = `final_code/` | 0.9256 |

## Run the final model

```
python eval_project_b.py --model final_code/submission/model.py \
    --preprocess final_code/submission/preprocess.py \
    --weights final_code/submission/model.pt --csv url_train.csv
```
Requirements: Python 3.10+, torch, numpy, scipy, scikit-learn (no `transformers` needed at inference).
