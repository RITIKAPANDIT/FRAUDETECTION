# Financial Fraud Detection using ML

A binary classifier that flags fraudulent card transactions, built to demonstrate
the exact toolkit called out in data-science JDs: Python, Pandas, Scikit-learn,
Random Forest, XGBoost/Gradient Boosting, feature engineering, class-imbalance
handling, and SHAP explainability.

## Important: about the data

This sandbox has no network access to Kaggle or OpenML (both are blocked here),
so there was no way to pull a real public fraud dataset. Rather than skip the
imbalance/class-separation problem entirely, this project **simulates** transaction
data with a mixture model: genuine and fraudulent transactions are drawn from two
different underlying distributions (fraud transactions skew toward larger
distances from home/last transaction, higher deviation from a customer's usual
spend, card-not-present, odd hours, burst activity), with an 18% "mimic" fraud
population deliberately drawn from the legitimate distribution so the problem
isn't trivially separable. The feature schema (`distance_from_home`,
`distance_from_last_transaction`, `ratio_to_median_purchase_price`,
`repeat_retailer`, `used_chip`, `used_pin_number`, `online_order`) mirrors the
shape of well-known public card-fraud datasets, so swapping in a real dataset
later only requires pointing `train.py` at a CSV with the same columns.

**Be upfront about this in interviews** — it's a real, working ML pipeline with
genuine metrics on simulated data, not a claim of having worked with production
fraud data.

## Results

Random Forest (`class_weight="balanced"`) was the best of the three approaches
tried, evaluated on a held-out, stratified 20% test set (12,000 transactions,
1.2% fraud rate):

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **Random Forest (class-weighted)** | **0.992** | **0.854** | **0.918** | **0.948** | **0.878** |
| Random Forest (SMOTE-resampled) | 0.743 | 0.861 | 0.797 | 0.944 | 0.871 |
| XGBoost (scale_pos_weight) | 0.976 | 0.854 | 0.911 | 0.930 | 0.860 |

Confusion matrix, Random Forest (class-weighted), on the 12,000-row test set:

```
                 predicted legit   predicted fraud
actual legit         11,855              1
actual fraud             21            123
```

123 of 144 fraud cases caught (85.4% recall) with only 1 false positive out of
11,856 legitimate transactions (99.2% precision) — a strong precision/recall
trade-off for a task where false positives (blocking a real customer) and false
negatives (missing real fraud) both carry real cost.

### Why three approaches to class imbalance

The `is_fraud` label is ~1.2% positive, so a model that always predicts "legit"
would be 98.8% "accurate" while being useless. Three ways of handling that were
compared directly instead of assuming one would work:
- **Class weighting** (`class_weight="balanced"` / `scale_pos_weight`) — penalizes
  missing a fraud case more than misclassifying a legit one, without touching the
  training data itself.
- **SMOTE** — synthetically oversamples the minority class before training.
- Both beat an unweighted baseline; class-weighting won on precision/F1 here,
  SMOTE edged it out on recall alone. Reporting all three rather than only the
  winner is deliberate — it's the honest way to justify a modeling choice.

### SHAP explainability

`src/explain.py` runs `shap.TreeExplainer` on the winning Random Forest model
and saves `results/shap_bar_summary.png` (global feature importance) and
`results/shap_beeswarm_summary.png` (direction + magnitude per feature). Top
drivers of a fraud prediction, by mean |SHAP value|:

1. `combined_distance` (distance from home + from last transaction)
2. `ratio_to_median_purchase_price` (how anomalous the amount is vs. the customer's usual spend)
3. `distance_from_last_transaction`
4. `distance_from_home`
5. `merchant_risk_score`

This matches domain intuition — "far from home, far from the last transaction,
spending way more than usual" is a classic fraud signature — which is itself a
useful sanity check that the model learned something real rather than a spurious
correlation.

## Project layout

```
FraudDetection/
├── requirements.txt
├── README.md
├── data/
│   └── generate_data.py       # synthetic transaction generator (mixture model)
├── src/
│   ├── features.py            # shared feature engineering
│   ├── train.py                # train RF + XGBoost, 3 imbalance strategies, metrics
│   └── explain.py             # SHAP explainability on the winning model
├── tests/
│   └── test_pipeline.py       # sanity tests for data gen + feature engineering
└── results/                    # generated: metrics.json, trained models, SHAP plots
```

## Run it

```bash
pip install -r requirements.txt
python data/generate_data.py     # writes data/transactions.csv
python src/train.py               # trains RF + XGBoost, writes results/metrics.json
python src/explain.py             # SHAP plots, needs src/train.py to have run first
python tests/test_pipeline.py     # sanity tests, no training required
```

## Feature engineering

Beyond the 15 raw transaction fields, `src/features.py` derives:
- `amount_log` — log-transform to tame the right-skewed spend distribution
- `card_not_present` — proxy flag (`1 - used_chip`) for card-not-present risk
- `high_velocity_flag` — 4+ transactions in the last 24h
- `combined_distance` — sum of distance-from-home and distance-from-last-transaction
- `high_deviation_flag` — spend more than 2.2x the customer's usual purchase size
- `night_txn_flag` — transaction between midnight and 4am

## Next steps if extended with a real dataset

- Swap `data/generate_data.py`'s output for a real labeled dataset with the same
  column names — no other code changes required.
- Add a proper train/validation/test split with time-based ordering (fraud
  detection is a temporal problem in production; this version uses a random
  split, which is fine for a synthetic dataset but not realistic for deployment).
- Threshold tuning against a business cost matrix (cost of a false positive vs.
  a missed fraud case) instead of the default 0.5 cutoff used here.
