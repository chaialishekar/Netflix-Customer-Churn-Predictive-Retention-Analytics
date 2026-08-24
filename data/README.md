# Data

This folder is intentionally empty in version control (see `.gitignore`) — raw customer data should not be committed.

## Setup

1. Download the dataset from Kaggle: **Netflix Customer Churn Dataset**.
2. Place the file here as: `data/netflix_customer_churn.csv`
3. Run `python src/data_prep.py` — this creates `data/processed/` with cleaned and feature-engineered outputs used by the rest of the pipeline.

## Expected columns

See [`../docs/data_dictionary.md`](../docs/data_dictionary.md) for the full field list, types, and business relevance of each column, including the target label `churned`.
