# Exploration · does headline sentiment separate Fox from NBC? (11/14)

VADER sentiment (vaderSentiment) on all 64,045 training headlines (v16 data set). Test set = the 942-link
holdout (course links, never trained on). Script: `sentiment_exp.py` (needs `pip install vaderSentiment`).
Caveat: our headlines are lower-cased with digits removed, and VADER also reads capitals and punctuation.

## 1. Distribution
| | mean compound | negative | neutral | positive |
|---|---|---|---|---|
| Fox | -0.137 | 48.0% | 26.6% | 25.4% |
| NBC | -0.118 | 41.3% | 37.6% | 21.1% |
| course links only: Fox | -0.152 | 50.7% | 23.2% | 26.1% |
| course links only: NBC | -0.045 | 32.3% | 43.4% | 24.3% |

The difference is in intensity, not direction: Fox headlines are more often emotional both ways (more negative AND more
positive); NBC headlines are more often neutral. Polarity alone barely separates them (AUC 0.517); intensity |compound|
does a bit better (AUC 0.566). The 8 most negative and 8 most positive headlines are 15 of 16 Fox.

## 2. Confound: headline length
Fox headlines are longer (10.4 vs 8.4 words; word count alone AUC 0.719, far above sentiment). Longer headlines carry
more sentiment words. Within every length bucket Fox is still more intense and less often neutral, and the gap grows with
length (12-14 words: neutral 17.8% Fox vs 28.1% NBC). So part of the effect is length, part is real.

## 3. Prediction (942 holdout; majority class 0.518)
- sentiment only: logistic regression 0.555 · random forest 0.660 (it can use "neutral → NBC")
- NB-SVM 0.849 → NB-SVM + sentiment 0.852
- RoBERTa + NB-SVM stacked 0.900 → + sentiment 0.899
Sentiment is a real but weak signal, and the text models already capture it (the emotional words are in the text).

Compare: a past Penn team (Medium, Sep 2025) reported 53% with VADER + random forest and 79-83% with "source-specific
sentiment models" (models trained on Fox/NBC text, i.e. text classifiers in disguise).
