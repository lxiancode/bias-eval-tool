"""
Generate sample datasets for testing the Algorithmic Bias Evaluation Tool.

Creates two CSV files:
    1. sample_fixed_groups.csv — fixed group labels (G column)
    2. sample_prob_groups.csv  — probabilistic group membership (G_BISG* columns)
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000

# ---------------------------------------------------------------------------
# Fixed groups dataset
# ---------------------------------------------------------------------------

groups = np.random.choice(["White", "Black", "Hispanic", "Asian/Pacific Islander"], size=N, p=[0.5, 0.2, 0.2, 0.1])

# True outcome (with group-dependent base rates to create realistic disparity)
base_rates = {"White": 0.3, "Black": 0.35, "Hispanic": 0.32, "Asian/Pacific Islander": 0.28}
y = np.array([np.random.binomial(1, base_rates[g]) for g in groups])

# Model predicted probability (correlated with Y but with group-dependent noise)
noise_scales = {"White": 0.15, "Black": 0.2, "Hispanic": 0.18, "Asian/Pacific Islander": 0.16}
prob = np.clip(
    y * 0.6 + (1 - y) * 0.3 + np.array([np.random.normal(0, noise_scales[g]) for g in groups]),
    0.01, 0.99,
)

# Binary prediction at threshold 0.5
yhat = (prob > 0.5).astype(int)

df_fixed = pd.DataFrame({"G": groups, "Prob": prob.round(4), "Yhat": yhat, "Y": y})
df_fixed.to_csv("sample_fixed_groups.csv", index=False)
print(f"Created sample_fixed_groups.csv with {N} rows")
print(f"  Groups: {df_fixed['G'].value_counts().to_dict()}")
print(f"  Y mean: {y.mean():.3f}, Yhat mean: {yhat.mean():.3f}")
print()

# ---------------------------------------------------------------------------
# Probabilistic groups dataset (BISG-style)
# ---------------------------------------------------------------------------

# True groups (hidden)
true_groups = np.random.choice(
    ["BISGwhite", "BISGblack", "BISGhisp", "BISGapi", "BISGaian", "BISGmulti"],
    size=N,
    p=[0.55, 0.15, 0.15, 0.08, 0.02, 0.05],
)

# Generate BISG probabilities (imperfect — correlated with truth but noisy)
group_names = ["BISGwhite", "BISGblack", "BISGhisp", "BISGapi", "BISGaian", "BISGmulti"]
prob_cols = {}
for gn in group_names:
    is_true = (true_groups == gn).astype(float)
    raw = is_true * 0.7 + np.random.dirichlet(np.ones(6))[group_names.index(gn)] * 0.3 + np.random.normal(0, 0.05, N)
    prob_cols[f"G_{gn}"] = np.clip(raw, 0.001, 0.999)

# Normalize so rows sum to 1
prob_df = pd.DataFrame(prob_cols)
prob_df = prob_df.div(prob_df.sum(axis=1), axis=0)

# True outcome
base_rates_bisg = {
    "BISGwhite": 0.3, "BISGblack": 0.35, "BISGhisp": 0.32,
    "BISGapi": 0.28, "BISGaian": 0.33, "BISGmulti": 0.31,
}
y2 = np.array([np.random.binomial(1, base_rates_bisg[g]) for g in true_groups])
prob2 = np.clip(
    y2 * 0.6 + (1 - y2) * 0.3 + np.random.normal(0, 0.17, N),
    0.01, 0.99,
)
yhat2 = (prob2 > 0.5).astype(int)

df_prob = prob_df.round(4).copy()
df_prob["Prob"] = prob2.round(4)
df_prob["Yhat"] = yhat2
df_prob["Y"] = y2
df_prob.to_csv("sample_prob_groups.csv", index=False)
print(f"Created sample_prob_groups.csv with {N} rows")
print(f"  Group probability columns: {list(prob_df.columns)}")
print(f"  Y mean: {y2.mean():.3f}, Yhat mean: {yhat2.mean():.3f}")
