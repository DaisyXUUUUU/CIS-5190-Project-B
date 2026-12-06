
import re
from runpy import run_path
from pathlib import Path
from urllib.parse import urlparse
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# 1. Load V3 dataset


DATA_PATH = Path(__file__).resolve().parents[1] / "ziyue_code/data/train_full_v3.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)



# 2. Identify news source


def get_source(url):
    domain = urlparse(str(url)).hostname

    if domain is None:
        return "Other"

    domain = domain.lower()

    if domain in ("foxnews.com", "www.foxnews.com"):
        return "Fox"

    if domain in ("nbcnews.com", "www.nbcnews.com"):
        return "NBC"

    return "Other"


df["source"] = df["url"].apply(get_source)
df = df[df["source"].isin(["Fox", "NBC"])].copy()

print("\nSource distribution:")
print(df["source"].value_counts())



# 3. Extract words from preprocessed model input


MODEL_PREPROCESS = (
    Path(__file__).resolve().parents[1]
    / "ziyue_code/model_v5/preprocess.py"
)
headline_text = run_path(str(MODEL_PREPROCESS))["headline_text"]


def extract_words(url):
    return re.findall(r"[a-z]+", headline_text(url))


df["words"] = df["url"].apply(extract_words)



# 4. Remove stopwords and URL artifacts


stopwords = set(ENGLISH_STOP_WORDS)

artifacts = {
    "rcna", "ncna", "www", "com",
    "hes", "shes", "heres",
    "isnt", "wasnt", "doesnt",
    "dont", "cant", "wont",
    "youre", "theyre", "weve",
}

stopwords.update(artifacts)


def filter_words(words):
    return [
        word
        for word in words
        if word not in stopwords
        and len(word) >= 3
    ]


df["filtered_words"] = df["words"].apply(filter_words)



# 5. Count word frequencies


fox_words = Counter(
    word
    for words in df.loc[
        df["source"] == "Fox", "filtered_words"
    ]
    for word in words
)

nbc_words = Counter(
    word
    for words in df.loc[
        df["source"] == "NBC", "filtered_words"
    ]
    for word in words
)

fox_total = sum(fox_words.values())
nbc_total = sum(nbc_words.values())

print("\nTotal filtered word tokens:")
print("Fox:", fox_total)
print("NBC:", nbc_total)

print("\nFox Top 20 Most Frequent Words:")
print(fox_words.most_common(20))

print("\nNBC Top 20 Most Frequent Words:")
print(nbc_words.most_common(20))



# 6. Compute smoothed Log-Odds


vocab = set(fox_words) | set(nbc_words)
vocab_size = len(vocab)

alpha = 0.5
results = []

for word in vocab:
    fox_count = fox_words[word]
    nbc_count = nbc_words[word]

    # Remove extremely rare words
    if fox_count + nbc_count < 30:
        continue

    fox_p = (
        (fox_count + alpha)
        / (fox_total + alpha * vocab_size)
    )

    nbc_p = (
        (nbc_count + alpha)
        / (nbc_total + alpha * vocab_size)
    )

    log_odds = (
        np.log(fox_p / (1 - fox_p))
        - np.log(nbc_p / (1 - nbc_p))
    )

    results.append({
        "word": word,
        "fox_count": fox_count,
        "nbc_count": nbc_count,
        "fox_per_1000_tokens": (
            fox_count / fox_total * 1000
        ),
        "nbc_per_1000_tokens": (
            nbc_count / nbc_total * 1000
        ),
        "log_odds": log_odds,
    })


results_df = pd.DataFrame(results)

# Save complete results
results_df = results_df.sort_values(
    "log_odds", ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "word_log_odds.csv",
    index=False
)



# 7. Plot function


def plot_distinctive_words(
    data,
    title,
    filename
):
    fox_top = data.nlargest(20, "log_odds")
    nbc_top = data.nsmallest(20, "log_odds")

    # Only retain words favoring each source
    fox_top = fox_top[fox_top["log_odds"] > 0]
    nbc_top = nbc_top[nbc_top["log_odds"] < 0]

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 8)
    )

    axes[0].barh(
        fox_top["word"].iloc[::-1],
        fox_top["log_odds"].iloc[::-1],
        color="darkred"
    )

    axes[0].set_title(
        "Fox News - " + title
    )
    axes[0].set_xlabel(
        "Log-Odds (Fox vs NBC)"
    )

    axes[1].barh(
        nbc_top["word"].iloc[::-1],
        -nbc_top["log_odds"].iloc[::-1],
        color="darkblue"
    )

    axes[1].set_title(
        "NBC News - " + title
    )
    axes[1].set_xlabel(
        "Log-Odds (NBC vs Fox)"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()



# 8. Analysis A: All distinctive words


print("\n===== Analysis A: Distinctive Words =====")

fox_top = results_df.nlargest(20, "log_odds")
nbc_top = results_df.nsmallest(20, "log_odds")

print("\nFox Top 20:")
print(fox_top.to_string(index=False))

print("\nNBC Top 20:")
print(nbc_top.to_string(index=False))

plot_distinctive_words(
    results_df,
    "Top 20 Distinctive Words",
    "distinctive_words.png"
)



# 9. Analysis B: Shared distinctive words



shared_df = results_df[
    (results_df["fox_count"] >= 10)
    & (results_df["nbc_count"] >= 10)
].copy()

print("\n===== Analysis B: Shared Words =====")

fox_shared = shared_df.nlargest(
    20, "log_odds"
)

nbc_shared = shared_df.nsmallest(
    20, "log_odds"
)

print("\nFox Top 20 Shared Words:")
print(fox_shared.to_string(index=False))

print("\nNBC Top 20 Shared Words:")
print(nbc_shared.to_string(index=False))

plot_distinctive_words(
    shared_df,
    "Top 20 Shared Distinctive Words",
    "shared_distinctive_words.png"
)

print("\nAnalysis complete!")
print("Figures saved to:", OUTPUT_DIR)
