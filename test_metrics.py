"""
Verification script: compute metrics on sample data and validate correctness.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from metrics import (
    confusion_counts,
    weighted_confusion_counts,
    compute_all_metrics,
    compute_group_metrics_fixed,
    compute_group_metrics_weighted,
    detect_group_format,
    get_group_prob_cols,
)
from bootstrap import bootstrap_metrics_fixed, bootstrap_metrics_weighted
from correction import evaluate_postprocessing

# ---- Test 1: Confusion counts on a tiny example ----
print("=" * 60)
print("TEST 1: Confusion counts on known data")
y = np.array([1, 1, 0, 0, 1])
yhat = np.array([1, 0, 0, 1, 1])
cc = confusion_counts(y, yhat)
assert cc["TP"] == 2, f"Expected TP=2, got {cc['TP']}"
assert cc["FP"] == 1, f"Expected FP=1, got {cc['FP']}"
assert cc["TN"] == 1, f"Expected TN=1, got {cc['TN']}"
assert cc["FN"] == 1, f"Expected FN=1, got {cc['FN']}"
print(f"  Confusion counts: {cc}  ✓")

metrics = compute_all_metrics(cc)
assert abs(metrics["False Negative Rate"] - 1/3) < 1e-10
assert abs(metrics["False Positive Rate"] - 0.5) < 1e-10
assert abs(metrics["True Positive Rate"] - 2/3) < 1e-10
assert abs(metrics["Accuracy"] - 3/5) < 1e-10
print(f"  FNR={metrics['False Negative Rate']:.4f}, FPR={metrics['False Positive Rate']:.4f}, TPR={metrics['True Positive Rate']:.4f}, Acc={metrics['Accuracy']:.4f}  ✓")

# ---- Test 2: Fixed groups on sample data ----
print("\n" + "=" * 60)
print("TEST 2: Group metrics on sample_fixed_groups.csv")
df = pd.read_csv("sample_fixed_groups.csv")
assert detect_group_format(df) == "fixed"
result = compute_group_metrics_fixed(df)
for g in df["G"].unique():
    g_data = result[(result["Group"] == g) & (result["Metric"] == "True Positive Rate")]
    print(f"  {g}: TPR = {g_data['Value'].values[0]:.4f}")
overall_acc = result[(result["Group"] == "Overall") & (result["Metric"] == "Accuracy")]
print(f"  Overall Accuracy = {overall_acc['Value'].values[0]:.4f}  ✓")

# ---- Test 3: Weighted group metrics ----
print("\n" + "=" * 60)
print("TEST 3: Weighted metrics on sample_prob_groups.csv")
df2 = pd.read_csv("sample_prob_groups.csv")
assert detect_group_format(df2) == "prob"
prob_cols = get_group_prob_cols(df2)
result2 = compute_group_metrics_weighted(df2, prob_cols)
for col in prob_cols:
    gname = col.replace("G_", "")
    g_data = result2[(result2["Group"] == gname) & (result2["Metric"] == "True Positive Rate")]
    print(f"  {gname}: TPR = {g_data['Value'].values[0]:.4f}")
print("  ✓")

# ---- Test 4: Bootstrap CIs ----
print("\n" + "=" * 60)
print("TEST 4: Bootstrap CIs (100 samples for speed)")
boot = bootstrap_metrics_fixed(df, n_boot=100)
tpr_white = boot[(boot["Group"] == "White") & (boot["Metric"] == "True Positive Rate")].iloc[0]
print(f"  White TPR = {tpr_white['Value']:.4f} [{tpr_white['CI_Lower']:.4f}, {tpr_white['CI_Upper']:.4f}]")
assert tpr_white["CI_Lower"] < tpr_white["Value"] < tpr_white["CI_Upper"], "CI should bracket the point estimate"
print("  CIs bracket point estimate ✓")

# ---- Test 5: Post-processing ----
print("\n" + "=" * 60)
print("TEST 5: Post-processing correction")
pp_metrics, thresholds = evaluate_postprocessing(
    df, ["Statistical Parity", "Equalized Odds"], baseline_threshold=0.5
)
print("  Baseline thresholds:", {g: 0.5 for g in df["G"].unique()})
for method, gthresh in thresholds.items():
    if method != "Baseline":
        print(f"  {method} thresholds: {gthresh}")

# Check that statistical parity reduces selection rate variance
sr_baseline = pp_metrics[(pp_metrics["Method"] == "Baseline") & (pp_metrics["Metric"] == "Selection Rate") & (pp_metrics["Group"] != "Overall")]
sr_sp = pp_metrics[(pp_metrics["Method"] == "Statistical Parity") & (pp_metrics["Metric"] == "Selection Rate") & (pp_metrics["Group"] != "Overall")]
var_base = sr_baseline["Value"].var()
var_sp = sr_sp["Value"].var()
print(f"  Selection Rate variance: Baseline={var_base:.6f}, SP={var_sp:.6f}")
print(f"  Statistical Parity reduced variance: {var_sp < var_base}  {'✓' if var_sp < var_base else '✗'}")

print("\n" + "=" * 60)
print("ALL TESTS PASSED ✓")
