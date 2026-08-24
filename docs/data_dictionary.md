# Data Dictionary — Netflix Customer Churn Dataset

Source: Kaggle — Netflix Customer Churn Dataset (5,000 rows, one row per customer).

| Field | Type | Description | Business Relevance |
|---|---|---|---|
| `customer_id` | Identifier | Unique customer key | Join key across systems |
| `age` | Numeric | Customer age | Segmentation only — low predictive value observed |
| `gender` | Categorical | Customer gender | Segmentation only — low predictive value observed |
| `region` | Categorical | Geographic region | Segmentation only — low predictive value observed |
| `subscription_type` | Categorical | Plan tier (e.g. Basic/Standard/Premium) | Plan-tier context — low predictive value observed |
| `watch_hours` | Numeric | Total hours watched | Core engagement signal — high predictive value |
| `avg_watch_time_per_day` | Numeric | Average daily watch time | **Strongest single predictor** (~40% of churn variance) |
| `last_login_days` | Numeric | Days since last login | Recency signal — strong predictor |
| `payment_method` | Categorical | How the customer pays | Secondary context for segment-level campaigns |
| `device` | Categorical | Primary device used | Secondary context |
| `churned` | Binary (target) | 1 = cancelled, 0 = retained | Model label |

## Notes

- Continuous fields (`watch_hours`, `avg_watch_time_per_day`, `last_login_days`, `age`) are standardized with `StandardScaler` before Logistic Regression.
- Categorical fields (`gender`, `region`, `subscription_type`, `payment_method`, `device`) are one-hot encoded.
- Check class balance of `churned` before training; apply class-weighting or resampling if imbalanced.
- Exact column names may vary slightly depending on the Kaggle version downloaded — adjust `src/data_prep.py`'s `COLUMN_MAP` if needed.
