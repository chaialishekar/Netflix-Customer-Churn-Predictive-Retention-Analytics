"""
Stage 4 of the process model: Model & Score (training half).

Trains Logistic Regression and Random Forest on the engineered
features, cross-validates, reports accuracy/AUC/precision/recall,
prints feature importance, and saves the champion model.
"""
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

IN_PATH = os.path.join("data", "processed", "features.csv")
MODEL_DIR = "models"
ID_COL = "customer_id"
TARGET_COL = "churned"


def load_xy():
    df = pd.read_csv(IN_PATH)
    drop_cols = [c for c in [ID_COL, TARGET_COL, "age_bucket"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    X = X.select_dtypes(include=["number", "bool"])
    y = df[TARGET_COL]
    return X, y


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.3f}  AUC: {auc:.3f}")
    print(classification_report(y_test, preds, target_names=["Retained", "Churned"]))
    return acc, auc


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    X, y = load_xy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Logistic Regression ---
    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(X_train, y_train)
    cv_scores = cross_val_score(logreg, X_train, y_train, cv=5, scoring="roc_auc")
    print(f"Logistic Regression CV AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
    lr_acc, lr_auc = evaluate("Logistic Regression", logreg, X_test, y_test)

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_acc, rf_auc = evaluate("Random Forest", rf, X_test, y_test)

    # Feature importance (business-readable drivers)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 10 churn drivers (Random Forest feature importance):")
    print(importances.head(10))

    # Champion model = whichever has higher AUC (defaults to Random Forest per README results)
    champion_name, champion_model, champion_auc = (
        ("random_forest", rf, rf_auc) if rf_auc >= lr_auc else ("logistic_regression", logreg, lr_auc)
    )
    joblib.dump(champion_model, os.path.join(MODEL_DIR, f"{champion_name}.joblib"))
    print(f"\nChampion model: {champion_name} (AUC {champion_auc:.3f}) saved to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
