"""Train a small stock-pledge default model and write submission probabilities."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--sample", type=Path, default=Path("data/sample_submission.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--target", default="IsDefault")
    parser.add_argument("--date-col", help="Use the latest dates as the validation set")
    parser.add_argument("--drop", nargs="*", default=[], help="Exclude IDs or post-outcome fields")
    args = parser.parse_args()

    train, test, sample = (pd.read_csv(path) for path in (args.train, args.test, args.sample))
    if args.target not in train or args.target not in sample:
        parser.error("The target must appear in both train and sample; check --target.")
    y = train[args.target]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        parser.error("Training targets must contain both binary classes and no missing values.")

    keys = [c for c in sample if c != args.target]
    if len(sample) != len(test):
        parser.error("Sample and test row counts differ.")
    if keys:
        if any(c not in test for c in keys):
            parser.error("The sample identifier columns are missing from the test CSV.")
        expected = pd.MultiIndex.from_frame(sample[keys])
        available = pd.MultiIndex.from_frame(test[keys])
        if not (expected.is_unique and available.is_unique):
            parser.error("Sample and test identifiers must be unique.")
        order = available.get_indexer(expected)
        if (order < 0).any():
            parser.error("Sample identifiers do not match the test CSV.")

    excluded = {args.target, args.date_col, *keys, *args.drop}
    cols = [c for c in train if c in test and c not in excluded]
    if not cols:
        parser.error("No common feature columns remain.")
    X = train[cols].replace([np.inf, -np.inf], np.nan)
    X_test = test[cols].replace([np.inf, -np.inf], np.nan)
    if args.date_col:
        if args.date_col not in train:
            parser.error("--date-col does not exist in train.")
        dates = pd.to_datetime(train[args.date_col], errors="coerce")
        if dates.isna().any():
            parser.error("--date-col contains missing or unparseable dates.")
        cutoff = dates.sort_values().iloc[int(len(dates) * 0.8)]
        fit, holdout = dates < cutoff, dates >= cutoff
        X_fit, X_val, y_fit, y_val = X[fit], X[holdout], y[fit], y[holdout]
    else:
        if y.value_counts().min() < 2:
            parser.error("Stratified validation requires at least two examples per class.")
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
    if y_fit.nunique() != 2 or y_val.nunique() != 2:
        parser.error("Both splits must contain defaults and non-defaults.")

    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include=np.number)),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_exclude=np.number)),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    model.fit(X_fit, y_fit)
    scores = model.predict_proba(X_val)[:, 1]
    print(f"Validation: {len(y_val)} rows, default rate {y_val.mean():.1%}")
    print(f"ROC AUC: {roc_auc_score(y_val, scores):.4f}")
    print(f"Average precision: {average_precision_score(y_val, scores):.4f}")

    model.fit(X, y)
    probabilities = model.predict_proba(X_test)[:, 1]
    sample[args.target] = probabilities[order] if keys else probabilities
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.output, index=False)
    print(f"Wrote {len(sample)} predictions to {args.output}")


if __name__ == "__main__":
    main()
