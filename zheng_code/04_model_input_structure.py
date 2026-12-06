from pathlib import Path
from runpy import run_path
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "ziyue_code/data/train_full_v3.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "figures"
MODEL_PREPROCESS = (
    Path(__file__).resolve().parents[1]
    / "ziyue_code/model_v5/preprocess.py"
)


def get_source(url):
    hostname = urlparse(str(url)).hostname

    if hostname is None:
        return "Other"

    hostname = hostname.lower()

    if hostname in ("foxnews.com", "www.foxnews.com"):
        return "Fox"

    if hostname in ("nbcnews.com", "www.nbcnews.com"):
        return "NBC"

    return "Other"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    headline_text = run_path(str(MODEL_PREPROCESS))["headline_text"]

    df = pd.read_csv(DATA_PATH)
    df["source"] = df["url"].apply(get_source)
    df = df[df["source"].isin(["Fox", "NBC"])].copy()

    # The course evaluator hides URL structure before prepare_data runs.
    # On train_full_v3.csv its full pipeline gives the same headline text.
    df["model_input"] = df["url"].apply(headline_text)
    df["model_input_length"] = df["model_input"].str.len()
    df["model_input_word_count"] = df["model_input"].str.split().str.len()

    print("Source distribution:")
    print(df["source"].value_counts().to_string())

    print("\nRaw URLs and model inputs:")
    examples = df.groupby("source").head(2)[["url", "model_input"]]
    for url, model_input in examples.itertuples(index=False, name=None):
        print(f"{url!r} -> {model_input!r}")

    print("\nPreprocessing examples with digits:")
    for url in (
        "https://www.nbcnews.com/tech/New-covid19-2024-iphone16-report-rcna12345",
        "https://www.nbcnews.com/health/Health_update_2020_ncna54321.html",
    ):
        print(f"{url!r} -> {headline_text(url)!r}")

    has_digit = df["model_input"].apply(lambda text: any(c.isdigit() for c in text))
    has_article_prefix = df["model_input"].str.contains(r"\b(?:rcna|ncna)", regex=True)
    print("\nModel inputs with digits:", has_digit.sum())
    print("Model inputs with rcna/ncna prefixes:", has_article_prefix.sum())

    features = ["model_input_length", "model_input_word_count"]
    summary = df.groupby("source")[features].agg(["mean", "median", "std"])
    print("\n===== Model Input Summary Statistics =====")
    print(summary.round(2).to_string())

    df[["url", "source", "model_input", *features]].to_csv(
        OUTPUT_DIR / "model_input_structure_features.csv",
        index=False
    )
    summary.to_csv(OUTPUT_DIR / "model_input_structure_summary.csv")

    plt.figure(figsize=(10, 6))
    bins = np.arange(0, df["model_input_length"].max() + 11, 10)

    for source, label, color in (
        ("Fox", "Fox News", "darkred"),
        ("NBC", "NBC News", "darkblue"),
    ):
        plt.hist(
            df.loc[df["source"] == source, "model_input_length"],
            bins=bins,
            alpha=0.55,
            density=True,
            color=color,
            label=label
        )

    plt.title("Model Input Length Distribution")
    plt.xlabel("Model Input Length (Characters)")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_input_length_distribution.png", dpi=300)
    plt.show()

    plt.figure(figsize=(9, 6))
    plt.boxplot(
        [
            df.loc[df["source"] == "Fox", "model_input_word_count"],
            df.loc[df["source"] == "NBC", "model_input_word_count"],
        ],
        tick_labels=["Fox News", "NBC News"],
        showfliers=False
    )
    plt.title("Model Input Word Count Comparison")
    plt.ylabel("Number of Words")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_input_word_count_boxplot.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
