"""
SHAP explainability for the best-performing model (Random Forest,
class_weight=balanced). Produces a global feature-importance summary
(bar chart), a beeswarm summary plot, and prints the top drivers with
their mean |SHAP value|.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

model = joblib.load("results/random_forest.joblib")
X_test = pd.read_csv("results/X_test.csv")

# SHAP on a sample of the test set for speed (TreeExplainer is fast, but keep it snappy)
sample = X_test.sample(n=min(2000, len(X_test)), random_state=42)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(sample)

# shap_values shape depends on sklearn/shap version: binary classifier may return
# a (n, features, 2) array or a list [class0, class1]. Normalize to the fraud-class array.
if isinstance(shap_values, list):
    sv_fraud = shap_values[1]
elif shap_values.ndim == 3:
    sv_fraud = shap_values[:, :, 1]
else:
    sv_fraud = shap_values

mean_abs_shap = pd.Series(
    np.abs(sv_fraud).mean(axis=0), index=sample.columns
).sort_values(ascending=False)

print("Top features by mean |SHAP value| (impact on fraud prediction):")
print(mean_abs_shap.head(10).round(4).to_string())

mean_abs_shap.to_csv("results/shap_feature_importance.csv", header=["mean_abs_shap"])

plt.figure()
shap.summary_plot(sv_fraud, sample, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("results/shap_bar_summary.png", dpi=130)
plt.close()

plt.figure()
shap.summary_plot(sv_fraud, sample, show=False)
plt.tight_layout()
plt.savefig("results/shap_beeswarm_summary.png", dpi=130)
plt.close()

print("\nSaved results/shap_bar_summary.png, results/shap_beeswarm_summary.png, "
      "results/shap_feature_importance.csv")
