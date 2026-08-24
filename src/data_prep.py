"""
Stage 1-2 of the process model: Data Sources -> Ingest & Clean.

Loads the raw Netflix customer churn CSV, validates schema, handles
nulls/duplicates, and writes a cleaned file to data/processed/.
"""
import os
import pandas as pd

RAW_PATH = os.path.join("data", "netflix_customer_churn.csv")
OUT_DIR = os.path.join("data", "processed")
OUT_PATH = os.path.join(OUT_DIR, "clean.csv")

# Adjust if your downloaded CSV uses slightly different column names.
REQUIRED_COLUMNS = [
    "customer_id",
    "age",
    "gender",
    "region",
    "subscription_type",
    "watch_hours",
    "avg_watch_time_per_day",
    "last_login_days",
    "payment_method",
    "device",
    "churned",
]


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Download the Kaggle dataset and place it there "
            f"(see data/README.md)."
        )
    return pd.read_csv(path)


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing expected columns: {missing}. "
            f"Update REQUIRED_COLUMNS in data_prep.py to match your CSV's actual headers."
        )


def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)

    # Drop exact duplicate customer records
    df = df.drop_duplicates(subset="customer_id")

    # Report null rates before handling
    null_rates = df[REQUIRED_COLUMNS].isna().mean().sort_values(ascending=False)
    print("Null rate by column:\n", null_rates[null_rates > 0])

    # Numeric fields: impute with median (documented, simple default)
    numeric_cols = ["age", "watch_hours", "avg_watch_time_per_day", "last_login_days"]
    for col in numeric_cols:
        if df[col].isna().any():
            median = df[col].median()
            df[col] = df[col].fillna(median)

    # Categorical fields: impute with "Unknown"
    categorical_cols = ["gender", "region", "subscription_type", "payment_method", "device"]
    for col in categorical_cols:
        df[col] = df[col].fillna("Unknown")

    # Target must be present and binary
    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    after = len(df)
    print(f"Rows: {before} -> {after} after de-dup and null handling")
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_raw()
    validate_schema(df)
    df = clean(df)

    churn_rate = df["churned"].mean()
    print(f"Observed churn rate: {churn_rate:.1%}")

    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote cleaned data to {OUT_PATH}")


if __name__ == "__main__":
    main()
