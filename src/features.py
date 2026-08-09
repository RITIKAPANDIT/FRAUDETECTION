"""Feature engineering shared by train.py and explain.py."""
import numpy as np
import pandas as pd

RAW_FEATURES = [
    "amount", "hour_of_day", "day_of_week", "is_weekend",
    "distance_from_home", "distance_from_last_transaction",
    "ratio_to_median_purchase_price", "repeat_retailer", "used_chip",
    "used_pin_number", "online_order", "customer_tenure_days",
    "txn_count_last_24h", "merchant_risk_score", "is_foreign_transaction",
]

ENGINEERED_FEATURES = [
    "amount_log", "card_not_present", "high_velocity_flag",
    "combined_distance", "high_deviation_flag", "night_txn_flag",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["amount_log"] = np.log1p(df["amount"])
    df["card_not_present"] = 1 - df["used_chip"]
    df["high_velocity_flag"] = (df["txn_count_last_24h"] >= 4).astype(int)
    df["combined_distance"] = df["distance_from_home"] + df["distance_from_last_transaction"]
    df["high_deviation_flag"] = (df["ratio_to_median_purchase_price"] > 2.2).astype(int)
    df["night_txn_flag"] = df["hour_of_day"].between(0, 4).astype(int)
    return df
