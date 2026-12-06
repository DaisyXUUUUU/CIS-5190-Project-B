# Exploratory analysis, part 1: word choice and headline structure (Zheng Lyu)

Report Section 5.1. Four scripts that compare how Fox News and NBC News write their links. All read
`../ziyue_code/data/train_full_v3.csv` and write figures and tables to `zheng_code/figures/`.
They can be run from any folder:

```bash
python zheng_code/01_dataset_inspection.py
python zheng_code/02_word_choice.py
python zheng_code/03_url_structure.py
python zheng_code/04_model_input_structure.py
```

| Script | What it does | Output |
|---|---|---|
| `01_dataset_inspection.py` | label counts, duplicate URLs, data origin | printed only |
| `02_word_choice.py` | distinctive words per outlet: smoothed log-odds on the cleaned headline words (stop words removed, words seen at least 30 times) | `distinctive_words.png`, `shared_distinctive_words.png`, `word_log_odds.csv` |
| `03_url_structure.py` | structure of the raw links: path depth, slug length, word count, digits, NBC article IDs | `slug_length_distribution.png`, `slug_word_count_boxplot.png`, `path_depth_distribution.png`, `numeric_pattern_comparison.png`, summary CSVs |
| `04_model_input_structure.py` | the same comparison on what the model actually sees (headline words only) | `model_input_length_distribution.png`, `model_input_word_count_boxplot.png`, summary CSVs |

`02` and `04` clean the links with `headline_text` from `../ziyue_code/model_v5/preprocess.py`, the same
function the submitted models use. Note that `03` describes the raw links, which the leaderboard hides
(only the headline words remain), so those differences cannot be used by the model; `04` shows what is left.

Requirements: pandas, numpy, matplotlib, scikit-learn (`02` uses its stop word list).
