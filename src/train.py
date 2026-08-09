"""
Train Random Forest and XGBoost fraud classifiers, handle class imbalance two
ways (class-weighting and SMOTE oversampling), and report precision / recall /
F1 / ROC-AUC on a held-out, stratified test set.
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, "src")
from features import ALL_FEATURES, engineer_features  # noqa: E402


def evaluate(name, y_true, y_pred, y_proba):
    metrics = {
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "pr_auc": round(average_precision_score(y_true, y_proba), 4),
    }
    print(f"\n=== {name} ===")
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_true, y_pred, target_names=["legit", "fraud"], digits=4))
    print("Confusion matrix [rows=true, cols=pred] (legit, fraud):")
    print(confusion_matrix(y_true, y_pred))
    return metrics


def main():
    t0 = time.time()
    df = pd.read_csv("data/transactions.csv")
    df = engineer_features(df)

    X = df[ALL_FEATURES]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train)} rows ({y_train.mean():.4%} fraud) | "
          f"Test: {len(X_test)} rows ({y_test.mean():.4%} fraud)")

    results = {}

    # --- Random Forest, class_weight='balanced' ---
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_pred = (rf_proba >= 0.5).astype(int)
    results["random_forest_class_weighted"] = evaluate(
        "Random Forest (class_weight=balanced)", y_test, rf_pred, rf_proba
    )
    joblib.dump(rf, "results/random_forest.joblib")

    # --- Random Forest + SMOTE oversampling (explicit imbalance handling) ---
    sm = SMOTE(random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
    rf_smote = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        random_state=42, n_jobs=-1,
    )
    rf_smote.fit(X_train_sm, y_train_sm)
    rf_sm_proba = rf_smote.predict_proba(X_test)[:, 1]
    rf_sm_pred = (rf_sm_proba >= 0.5).astype(int)
    results["random_forest_smote"] = evaluate(
        "Random Forest (SMOTE-resampled training set)", y_test, rf_sm_pred, rf_sm_proba
    )

    # --- XGBoost, scale_pos_weight for imbalance ---
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos
    xgb = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr", random_state=42, n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_proba = xgb.predict_proba(X_test)[:, 1]
    xgb_pred = (xgb_proba >= 0.5).astype(int)
    results["xgboost_scale_pos_weight"] = evaluate(
        "XGBoost (scale_pos_weight)", y_test, xgb_pred, xgb_proba
    )
    joblib.dump(xgb, "results/xgboost.joblib")

    # persist test split for the explainability step
    X_test.to_csv("results/X_test.csv", index=False)
    y_test.to_csv("results/y_test.csv", index=False)

    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone in {time.time() - t0:.1f}s. Metrics written to results/metrics.json")


if __name__ == "__main__":
    main()
