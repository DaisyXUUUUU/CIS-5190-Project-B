from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from model import LABELS, Model, hashed_counts
from preprocess import prepare_data


def main():
    parser = argparse.ArgumentParser(description="Train hashed TF-IDF + logistic regression and save model.pt")
    parser.add_argument("--csv", type=str, default="../data/url_train.csv")
    parser.add_argument("--output", type=str, default="model.pt")
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--cv", action="store_true", help="Also report 5-fold cross-validation accuracy")
    args = parser.parse_args()

    texts, labels = prepare_data(args.csv)
    y = np.array([LABELS.index(l) for l in labels])
    counts = hashed_counts(texts)

    if args.cv:
        pipe = make_pipeline(TfidfTransformer(sublinear_tf=True), LogisticRegression(C=args.C, max_iter=3000))
        scores = cross_val_score(pipe, counts, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
        print(f"5-fold CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")

    transformer = TfidfTransformer(sublinear_tf=True).fit(counts)
    clf = LogisticRegression(C=args.C, max_iter=3000).fit(transformer.transform(counts), y)

    model = Model()
    model.idf.copy_(torch.tensor(transformer.idf_, dtype=torch.float32))
    with torch.no_grad():
        model.weight.copy_(torch.tensor(clf.coef_[0], dtype=torch.float32))
        model.bias.copy_(torch.tensor(clf.intercept_, dtype=torch.float32))
    torch.save(model.state_dict(), args.output)
    print(f"Trained on {len(texts)} links, saved to {args.output}")


if __name__ == "__main__":
    main()
