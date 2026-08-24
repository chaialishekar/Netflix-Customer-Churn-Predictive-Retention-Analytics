"""
Stage 3 of the process model: Feature Engineering.

Reads data/processed/clean.csv, builds engagement features and age
buckets, encodes categoricals, scales continuous fields, and writes
data/processed/features.csv ready for modeling.
"""
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

IN_PATH = os.path.join("data", "processed", "clean.csv")
OUT_PATH = os.path.join("data", "processed", "features.csv")

CATEGORICAL_COLS = ["gender", "region", "subscription_type", "payment_method", "device", "age_bucket"]
CONTINUOUS_COLS = ["age", "watch_hours", "avg_watch_time_per_day", "last_login_days"]


def add_age_buckets(df: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 18, 25, 35, 45, 55, 65, 120]
    labels = ["<18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    df["age_bucket"] = pd.cut(df["age"], bins=bins, labels=labels, right=False)
    return df


def scale_continuous(df: pd.DataFrame) -> pd.DataFrame:
    scaler = StandardScaler()
    df[[f"{c}_scaled" for c in CONTINUOUS_COLS]] = scaler.fit_transform(df[CONTINUOUS_COLS])
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)


def main():
    df = pd.read_csv(IN_PATH)
    df = add_age_buckets(df)
    df = scale_continuous(df)
    df = encode_categoricals(df)

    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote engineered features to {OUT_PATH}")
    print(f"Feature columns: {df.shape[1]} | Rows: {df.shape[0]}")


if __name__ == "__main__":
    main()
