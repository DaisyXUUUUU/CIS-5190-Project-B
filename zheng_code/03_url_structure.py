
import re
from pathlib import Path
from urllib.parse import urlparse, unquote

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# 1. Configuration


DATA_PATH = Path(__file__).resolve().parents[1] / "ziyue_code/data/train_full_v3.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOX_COLOR = "darkred"
NBC_COLOR = "darkblue"



# 2. Load V3 dataset


df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)



# 3. Identify news source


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


df["source"] = df["url"].apply(get_source)
df = df[df["source"].isin(["Fox", "NBC"])].copy()

print("\nSource distribution:")
print(df["source"].value_counts().to_string())



# 4. Extract URL structure


def extract_url_features(url):
    parsed = urlparse(str(url))

    path = unquote(parsed.path).strip("/")

    # Split URL path
    segments = [
        segment
        for segment in path.split("/")
        if segment
    ]

    # Final path segment
    slug = segments[-1].lower() if segments else ""

    # Detect NBC-style article IDs
    id_matches = re.findall(
        r"(?:rcna|ncna)\d+",
        slug,
        flags=re.IGNORECASE
    )

    has_article_id = len(id_matches) > 0

    # Remove article IDs, usually at the end
    clean_slug = re.sub(
        r"(?:[-_]?)(?:rcna|ncna)\d+",
        "",
        slug,
        flags=re.IGNORECASE
    ).strip("-_")

    # Extract words (exclude numbers)
    words = re.findall(
        r"[a-z]+",
        clean_slug
    )

    # Ignore standalone numbers in word count
    meaningful_words = [
        word
        for word in words
        if len(word) >= 2
    ]

    # Generic numeric patterns
    has_digit = bool(re.search(r"\d", slug))

    numeric_groups = re.findall(r"\d+", slug)

    return pd.Series({
        "path_depth": len(segments),
        "slug_length": len(slug),
        "clean_slug_length": len(clean_slug),
        "slug_word_count": len(meaningful_words),
        "has_digit": has_digit,
        "numeric_group_count": len(numeric_groups),
        "has_article_id": has_article_id,
        "article_id_count": len(id_matches),
    })


features = df["url"].apply(extract_url_features)

df = pd.concat(
    [df, features],
    axis=1
)



# 5. Summary statistics


numeric_features = [
    "slug_length",
    "clean_slug_length",
    "slug_word_count",
    "path_depth",
    "numeric_group_count",
]

summary = df.groupby("source")[
    numeric_features
].agg(["mean", "median", "std"])

print("\n===== Summary Statistics =====")
print(summary.round(2).to_string())

summary.to_csv(
    OUTPUT_DIR / "url_structure_summary.csv"
)

# Binary feature proportions
binary_summary = df.groupby("source")[
    ["has_digit", "has_article_id"]
].mean() * 100

print("\n===== URL Pattern Percentages =====")
print(binary_summary.round(2).to_string())

binary_summary.to_csv(
    OUTPUT_DIR / "url_pattern_percentages.csv"
)



# 6. Figure 1: Slug length distribution


fox = df[df["source"] == "Fox"]
nbc = df[df["source"] == "NBC"]

plt.figure(figsize=(10, 6))

bins = np.arange(
    0,
    max(df["clean_slug_length"].max() + 10, 20),
    10
)

plt.hist(
    fox["clean_slug_length"],
    bins=bins,
    alpha=0.55,
    density=True,
    color=FOX_COLOR,
    label="Fox News"
)

plt.hist(
    nbc["clean_slug_length"],
    bins=bins,
    alpha=0.55,
    density=True,
    color=NBC_COLOR,
    label="NBC News"
)

plt.title(
    "URL Slug Length Distribution (Article IDs Removed)"
)
plt.xlabel("Slug Length (Characters)")
plt.ylabel("Probability Density")
plt.legend()

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "slug_length_distribution.png",
    dpi=300
)
plt.show()



# 7. Figure 2: Slug word count


plt.figure(figsize=(9, 6))

plt.boxplot(
    [
        fox["slug_word_count"],
        nbc["slug_word_count"]
    ],
    tick_labels=["Fox News", "NBC News"],
    showfliers=False
)

plt.title("URL Slug Word Count Comparison")
plt.ylabel("Number of Words")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "slug_word_count_boxplot.png",
    dpi=300
)
plt.show()



# 8. Figure 3: Path depth distribution


depth_counts = pd.crosstab(
    df["path_depth"],
    df["source"],
    normalize="columns"
) * 100

depth_counts = depth_counts.reindex(
    columns=["Fox", "NBC"],
    fill_value=0
)

ax = depth_counts.plot(
    kind="bar",
    figsize=(9, 6),
    color=[FOX_COLOR, NBC_COLOR],
    width=0.75
)

plt.title("URL Path Depth Distribution")
plt.xlabel("Path Depth (Number of Segments)")
plt.ylabel("Percentage of URLs (%)")
plt.xticks(rotation=0)
plt.legend(["Fox News", "NBC News"])
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "path_depth_distribution.png",
    dpi=300
)
plt.show()



# 9. Figure 4: Numeric pattern prevalence


pattern_data = binary_summary.loc[
    ["Fox", "NBC"],
    ["has_digit", "has_article_id"]
].T

pattern_data.index = [
    "Contains Digit",
    "Contains rcna/ncna ID"
]

ax = pattern_data.plot(
    kind="bar",
    figsize=(9, 6),
    color=[FOX_COLOR, NBC_COLOR],
    width=0.7
)

plt.title("Numeric Patterns in News URLs")
plt.xlabel("URL Feature")
plt.ylabel("Percentage of URLs (%)")
plt.xticks(rotation=0)
plt.ylim(0, 105)
plt.legend(["Fox News", "NBC News"])

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3
    )

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "numeric_pattern_comparison.png",
    dpi=300
)
plt.show()



# 10. Save extracted features


feature_columns = [
    "url",
    "source",
    "origin",
    "slug_length",
    "clean_slug_length",
    "slug_word_count",
    "path_depth",
    "has_digit",
    "numeric_group_count",
    "has_article_id",
    "article_id_count",
]

df[feature_columns].to_csv(
    OUTPUT_DIR / "url_structure_features.csv",
    index=False
)

print("\n===== Analysis Complete =====")
print("Total URLs analyzed:", len(df))
print("Figures and CSV files saved to:")
print(OUTPUT_DIR.resolve())
