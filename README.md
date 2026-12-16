# Stock pledge default prediction

A small Python baseline for Kaggle's [Stock Pledge Financing Default Prediction 2026](https://www.kaggle.com/competitions/stock-pledge-financing-default-prediction-2026). It scores the risk that a stock-backed financing contract defaults (`IsDefault = 1`).

The model uses regularized logistic regression with median imputation and scaling for numeric features, and one-hot encoding for categorical features. Preprocessing is fitted only on training rows during validation. The script reports ROC AUC and average precision, then refits on all labeled rows and writes probabilities in the sample submission order.

## Run it

Download the competition files separately from Kaggle. Put the train, test and sample CSVs under `data/`, or supply their exact filenames with `--train`, `--test` and `--sample`.

```sh
python -m pip install -r requirements.txt
python baseline.py
```

The default output is `submission.csv`. If there is a usable observation date, pass its column name with `--date-col` to hold out the most recent dates instead of using the default reproducible stratified split. Use `--drop` to exclude additional raw IDs and fields unavailable when the prediction would be made. Random-split metrics can be optimistic if contracts share borrowers or overlap in time, and holdout scores are not leaderboard scores.

Competition data and generated submissions are not included. This is an educational baseline, not a lending decision system.
