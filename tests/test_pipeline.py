"""
Lightweight sanity tests for the data generator and feature engineering --
no network/dataset dependency, runs in a few seconds.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np
import pandas as pd
from features import ALL_FEATURES, engineer_features

g_failures = 0


def check(cond, msg):
    global g_failures
    if cond:
        print(f"  PASS: {msg}")
    else:
        g_failures += 1
        print(f"  FAIL: {msg}")


def test_generated_data():
    print("test: generated dataset shape and fraud rate")
    from data import generate_data as gen
    df = gen.generate()
    check(len(df) == gen.N, "row count matches N")
    check(set(df["is_fraud"].unique()) <= {0, 1}, "is_fraud is binary")
    rate = df["is_fraud"].mean()
    check(0.005 < rate < 0.03, f"fraud rate {rate:.4f} is in a realistic 0.5%-3% band")
    check(df.isnull().sum().sum() == 0, "no missing values")


def test_feature_engineering():
    print("test: feature engineering")
    df = pd.DataFrame({
        "amount": [100.0, 50.0],
        "hour_of_day": [2, 14],
        "day_of_week": [1, 6],
        "is_weekend": [0, 1],
        "distance_from_home": [5.0, 60.0],
        "distance_from_last_transaction": [1.0, 40.0],
        "ratio_to_median_purchase_price": [1.0, 3.5],
        "repeat_retailer": [1, 0],
        "used_chip": [1, 0],
        "used_pin_number": [1, 0],
        "online_order": [0, 1],
        "customer_tenure_days": [500, 10],
        "txn_count_last_24h": [1, 6],
        "merchant_risk_score": [0.1, 0.8],
        "is_foreign_transaction": [0, 1],
    })
    out = engineer_features(df)
    check(all(f in out.columns for f in ALL_FEATURES), "all expected features present")
    check(out.loc[0, "night_txn_flag"] == 1, "row 0 (2am) flagged as night transaction")
    check(out.loc[1, "night_txn_flag"] == 0, "row 1 (2pm) not flagged as night transaction")
    check(out.loc[1, "high_deviation_flag"] == 1, "row 1 (ratio 3.5) flagged as high deviation")
    check(out.loc[1, "card_not_present"] == 1, "row 1 (no chip) flagged card_not_present")
    check(
        np.isclose(out.loc[1, "combined_distance"], 60.0 + 40.0),
        "combined_distance sums home + last-transaction distance",
    )


if __name__ == "__main__":
    test_generated_data()
    test_feature_engineering()
    if g_failures:
        print(f"\n{g_failures} FAILURE(S)")
        sys.exit(1)
    print("\nALL TESTS PASSED")
