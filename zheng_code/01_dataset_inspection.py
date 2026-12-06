import pandas as pd
from pathlib import Path
from urllib.parse import urlparse

df = pd.read_csv(Path(__file__).resolve().parents[1] / "ziyue_code/data/train_full_v3.csv")



df["source"] = df["url"].apply(
    lambda url: (
        "Fox" if "foxnews.com" in urlparse(url).netloc.lower()
        else "NBC" if "nbcnews.com" in urlparse(url).netloc.lower()
        else "Other"
    )
)

print("\nSource distribution:")
print(df["source"].value_counts())

print("\nDuplicate URLs:")
print(df["url"].duplicated().sum())

print("\nOrigin distribution:")
print(df["origin"].value_counts(dropna=False))
