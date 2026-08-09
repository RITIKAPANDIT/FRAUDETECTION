"""
Synthetic credit-card transaction generator for the Financial Fraud Detection project.

This sandbox has no network access to pull a real dataset (Kaggle/OpenML are both
blocked here), so this script *simulates* transaction data instead of downloading it.
That's disclosed up front in the README too -- this is a portfolio/learning project,
not a claim of having worked with a real production fraud dataset.

The feature schema below (distance_from_home, distance_from_last_transaction,
ratio_to_median_purchase_price, repeat_retailer, used_chip, used_pin_number,
online_order) mirrors the shape of well-known public card-fraud datasets, so the
project generalizes to a real dataset with minimal changes if one becomes available.

Fraud probability is generated from a weighted, noisy combination of the features
(not a random coin flip), so the resulting labels carry real, learnable signal --
this is what makes it meaningful to train and evaluate real classifiers on it.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 60000
FRAUD_BASE_RATE = 0.012  # ~1.2% -- realistic card-fraud imbalance


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _make_population(n, profile, rng):
    """Draw n transactions from either the 'legit' or 'fraud' distribution mixture."""
    p = profile
    hour_weights = np.array(p["hour_weights"], dtype=float)
    hour_weights /= hour_weights.sum()

    amount = rng.lognormal(mean=p["amount_mu"], sigma=p["amount_sigma"], size=n)
    hour_of_day = rng.choice(24, size=n, p=hour_weights)
    day_of_week = rng.integers(0, 7, size=n)
    distance_from_home = np.abs(rng.normal(loc=p["dist_home_mu"], scale=p["dist_home_sd"], size=n))
    distance_from_last_txn = np.abs(rng.normal(loc=p["dist_last_mu"], scale=p["dist_last_sd"], size=n))
    ratio_to_median_purchase = np.abs(rng.normal(loc=p["ratio_mu"], scale=p["ratio_sd"], size=n)) + 0.05
    repeat_retailer = rng.binomial(1, p["repeat_retailer_p"], size=n)
    used_chip = rng.binomial(1, p["used_chip_p"], size=n)
    used_pin_number = rng.binomial(1, p["used_pin_p"], size=n)
    online_order = rng.binomial(1, p["online_order_p"], size=n)
    customer_tenure_days = rng.integers(1, 3650, size=n)
    txn_count_last_24h = rng.poisson(lam=p["velocity_lambda"], size=n)
    merchant_risk_score = np.clip(rng.normal(loc=p["merchant_risk_mu"], scale=p["merchant_risk_sd"], size=n), 0, 1)
    is_foreign_txn = rng.binomial(1, p["foreign_p"], size=n)
    is_weekend = (day_of_week >= 5).astype(int)

    return pd.DataFrame({
        "amount": amount.round(2),
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "distance_from_home": distance_from_home.round(2),
        "distance_from_last_transaction": distance_from_last_txn.round(2),
        "ratio_to_median_purchase_price": ratio_to_median_purchase.round(3),
        "repeat_retailer": repeat_retailer,
        "used_chip": used_chip,
        "used_pin_number": used_pin_number,
        "online_order": online_order,
        "customer_tenure_days": customer_tenure_days,
        "txn_count_last_24h": txn_count_last_24h,
        "merchant_risk_score": merchant_risk_score.round(3),
        "is_foreign_transaction": is_foreign_txn,
    })


# Two underlying populations (mixture model) instead of a single distribution
# with a logit nudge -- this is closer to how real fraud differs structurally
# from genuine spend (different merchants, different hours, different velocity),
# not just a slightly-shifted version of the same behavior.
LEGIT_PROFILE = dict(
    amount_mu=3.0, amount_sigma=0.85,
    hour_weights=[1,1,1,1,1,1,2,4,6,7,8,8,8,7,7,7,7,6,6,5,4,3,2,1],
    dist_home_mu=5, dist_home_sd=6,
    dist_last_mu=2, dist_last_sd=4,
    ratio_mu=1.0, ratio_sd=0.3,
    repeat_retailer_p=0.85, used_chip_p=0.65, used_pin_p=0.5,
    online_order_p=0.25, velocity_lambda=1.1,
    merchant_risk_mu=0.2, merchant_risk_sd=0.12, foreign_p=0.02,
)

FRAUD_PROFILE = dict(
    amount_mu=3.6, amount_sigma=1.3,
    hour_weights=[6,7,8,7,6,4,2,1,1,1,1,1,1,1,1,1,2,2,3,4,5,5,6,6],
    dist_home_mu=42, dist_home_sd=30,
    dist_last_mu=32, dist_last_sd=28,
    ratio_mu=3.1, ratio_sd=1.4,
    repeat_retailer_p=0.15, used_chip_p=0.10, used_pin_p=0.05,
    online_order_p=0.82, velocity_lambda=4.2,
    merchant_risk_mu=0.62, merchant_risk_sd=0.2, foreign_p=0.32,
)

# A minority of fraud looks close to normal behavior (e.g. account takeover
# using otherwise-plausible patterns) -- keeps the problem realistically hard
# instead of perfectly separable.
FRAUD_MIMIC_SHARE = 0.18


def generate():
    n_fraud = int(round(N * FRAUD_BASE_RATE))
    n_legit = N - n_fraud
    n_fraud_mimic = int(round(n_fraud * FRAUD_MIMIC_SHARE))
    n_fraud_obvious = n_fraud - n_fraud_mimic

    legit_df = _make_population(n_legit, LEGIT_PROFILE, RNG)
    legit_df["is_fraud"] = 0

    fraud_obvious_df = _make_population(n_fraud_obvious, FRAUD_PROFILE, RNG)
    fraud_obvious_df["is_fraud"] = 1

    # mimic fraud: drawn from the legit profile, so it's genuinely hard to catch
    fraud_mimic_df = _make_population(n_fraud_mimic, LEGIT_PROFILE, RNG)
    fraud_mimic_df["is_fraud"] = 1

    df = pd.concat([legit_df, fraud_obvious_df, fraud_mimic_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/transactions.csv", index=False)
    print(f"Generated {len(df)} rows, fraud rate = {df['is_fraud'].mean():.4%}")
    print(df['is_fraud'].value_counts())
