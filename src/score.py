"""
Stage 4-5 of the process model: Serving Layer -> Retention Action input.

Loads the saved champion model, scores every customer, and outputs a
churn-risk score plus Low/Medium/High risk tier for retention ops to
action.
"""
import os
import glob
import joblib
import pandas as pd

FEATURES_PATH = os.path.join("data", "processed", "features.csv")
MODEL_DIR = "models"
OUT_PATH = os.path.join("data", "processed", "churn_risk_scores.csv")
ID_COL = "customer_id"
TARGET_COL = "churned"


def load_champion_model():
    candidates = glob.glob(os.path.join(MODEL_DIR, "*.joblib"))
    if not candidates:
        raise FileNotFoundError("No trained model found. Run src/train_model.py first.")
    # Most recently written model = champion
    latest = max(candidates, key=os.path.getmtime)
    print(f"Loading model: {latest}")
    return joblib.load(latest)


def risk_tier(prob: float) -> str:
    if prob >= 0.66:
        return "High"
    if prob >= 0.33:
        return "Medium"
    return "Low"


def main():
    df = pd.read_csv(FEATURES_PATH)
    model = load_champion_model()

    drop_cols = [c for c in [ID_COL, TARGET_COL, "age_bucket"] if c in df.columns]
    X = df.drop(columns=drop_cols).select_dtypes(include=["number", "bool"])

    df["churn_probability"] = model.predict_proba(X)[:, 1]
    df["risk_tier"] = df["churn_probability"].apply(risk_tier)

    out_cols = [ID_COL, "churn_probability", "risk_tier"] if ID_COL in df.columns else [
        "churn_probability", "risk_tier"
    ]
    result = df[out_cols].sort_values("churn_probability", ascending=False)
    result.to_csv(OUT_PATH, index=False)

    print(result["risk_tier"].value_counts())
    print(f"\nWrote churn-risk scores to {OUT_PATH}")


if __name__ == "__main__":
    main()
