"""
Post-processing correction methods for enforcing algorithmic fairness.

Implements four postprocessing methods from Table 2 of the RAND Tool user guide.
Each method finds group-specific thresholds on predicted probabilities that
minimize performance differences while optimizing overall algorithmic performance.

Methods:
    1. Statistical Parity — equalize selection rate across groups
    2. Equalized Odds — equalize TPR and FPR across groups
    3. Equalized Opportunity — equalize TPR across groups
    4. Equalized Error Rate — equalize FPR and FNR across groups
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from metrics import (
    confusion_counts,
    false_negative_rate,
    false_positive_rate,
    true_positive_rate,
    true_negative_rate,
    selection_rate,
    error_rate,
    accuracy,
    compute_all_metrics,
)


def _apply_threshold(prob: np.ndarray, threshold: float) -> np.ndarray:
    """Convert probabilities to binary predictions using a threshold."""
    return (prob > threshold).astype(float)


def _group_metric_at_threshold(
    y: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    metric_fn,
) -> float:
    """Compute a metric for a group at a given threshold."""
    yhat = _apply_threshold(prob, threshold)
    cc = confusion_counts(y, yhat)
    val = metric_fn(cc)
    return val if not np.isnan(val) else 0.0


def _overall_accuracy_at_thresholds(
    df: pd.DataFrame,
    groups: List[str],
    thresholds: Dict[str, float],
    group_col: str = "G",
    y_col: str = "Y",
    prob_col: str = "Prob",
) -> float:
    """Compute overall accuracy when each group has its own threshold."""
    correct = 0
    total = len(df)
    for g in groups:
        mask = df[group_col] == g
        sub = df.loc[mask]
        yhat = _apply_threshold(sub[prob_col].values, thresholds[g])
        correct += np.sum(sub[y_col].values == yhat)
    return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Optimization: find group-specific thresholds
# ---------------------------------------------------------------------------

def _optimize_thresholds(
    df: pd.DataFrame,
    groups: List[str],
    fairness_penalty_fn,
    group_col: str = "G",
    y_col: str = "Y",
    prob_col: str = "Prob",
    penalty_weight: float = 100.0,
    grid_size: int = 50,
) -> Dict[str, float]:
    """Find group-specific thresholds that maximize accuracy subject to fairness.

    Uses a coordinate-descent grid search to avoid scipy dependency:
        minimize  -accuracy + penalty_weight * fairness_violation

    Parameters
    ----------
    fairness_penalty_fn : callable(df, groups, thresholds, group_col, y_col, prob_col) -> float
        Returns a non-negative penalty measuring fairness violation.
    grid_size : number of candidate thresholds per group per iteration.
    """
    # Initialize all thresholds at 0.5
    best_thresholds = {g: 0.5 for g in groups}

    def objective(thresholds):
        acc = _overall_accuracy_at_thresholds(df, groups, thresholds, group_col, y_col, prob_col)
        penalty = fairness_penalty_fn(df, groups, thresholds, group_col, y_col, prob_col)
        return -acc + penalty_weight * penalty

    best_obj = objective(best_thresholds)

    # Coordinate descent: optimize one group's threshold at a time, repeat
    for iteration in range(5):
        improved = False
        for g in groups:
            candidates = np.linspace(0.05, 0.95, grid_size)
            for c in candidates:
                trial = dict(best_thresholds)
                trial[g] = c
                obj = objective(trial)
                if obj < best_obj:
                    best_obj = obj
                    best_thresholds[g] = c
                    improved = True
        if not improved:
            break

    return best_thresholds


# ---------------------------------------------------------------------------
# Fairness penalty functions
# ---------------------------------------------------------------------------

def _statistical_parity_penalty(df, groups, thresholds, group_col, y_col, prob_col):
    """Penalty: variance of selection rates across groups."""
    rates = []
    for g in groups:
        mask = df[group_col] == g
        sub = df.loc[mask]
        yhat = _apply_threshold(sub[prob_col].values, thresholds[g])
        cc = confusion_counts(sub[y_col].values, yhat)
        rates.append(selection_rate(cc))
    rates = [r for r in rates if not np.isnan(r)]
    return np.var(rates) if len(rates) > 1 else 0.0


def _equalized_odds_penalty(df, groups, thresholds, group_col, y_col, prob_col):
    """Penalty: variance of TPR + variance of FPR across groups."""
    tprs, fprs = [], []
    for g in groups:
        mask = df[group_col] == g
        sub = df.loc[mask]
        yhat = _apply_threshold(sub[prob_col].values, thresholds[g])
        cc = confusion_counts(sub[y_col].values, yhat)
        tpr_val = true_positive_rate(cc)
        fpr_val = false_positive_rate(cc)
        if not np.isnan(tpr_val):
            tprs.append(tpr_val)
        if not np.isnan(fpr_val):
            fprs.append(fpr_val)
    penalty = 0.0
    if len(tprs) > 1:
        penalty += np.var(tprs)
    if len(fprs) > 1:
        penalty += np.var(fprs)
    return penalty


def _equalized_opportunity_penalty(df, groups, thresholds, group_col, y_col, prob_col):
    """Penalty: variance of TPR across groups."""
    tprs = []
    for g in groups:
        mask = df[group_col] == g
        sub = df.loc[mask]
        yhat = _apply_threshold(sub[prob_col].values, thresholds[g])
        cc = confusion_counts(sub[y_col].values, yhat)
        val = true_positive_rate(cc)
        if not np.isnan(val):
            tprs.append(val)
    return np.var(tprs) if len(tprs) > 1 else 0.0


def _equalized_error_rate_penalty(df, groups, thresholds, group_col, y_col, prob_col):
    """Penalty: variance of FPR + variance of FNR across groups."""
    fprs, fnrs = [], []
    for g in groups:
        mask = df[group_col] == g
        sub = df.loc[mask]
        yhat = _apply_threshold(sub[prob_col].values, thresholds[g])
        cc = confusion_counts(sub[y_col].values, yhat)
        fpr_val = false_positive_rate(cc)
        fnr_val = false_negative_rate(cc)
        if not np.isnan(fpr_val):
            fprs.append(fpr_val)
        if not np.isnan(fnr_val):
            fnrs.append(fnr_val)
    penalty = 0.0
    if len(fprs) > 1:
        penalty += np.var(fprs)
    if len(fnrs) > 1:
        penalty += np.var(fnrs)
    return penalty


# Mapping from method name to penalty function
POSTPROCESSING_METHODS = {
    "Statistical Parity": _statistical_parity_penalty,
    "Equalized Odds": _equalized_odds_penalty,
    "Equalized Opportunity": _equalized_opportunity_penalty,
    "Equalized Error Rate": _equalized_error_rate_penalty,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def find_fair_thresholds(
    df: pd.DataFrame,
    method: str,
    group_col: str = "G",
    y_col: str = "Y",
    prob_col: str = "Prob",
    penalty_weight: float = 100.0,
) -> Dict[str, float]:
    """Find group-specific thresholds for a given fairness method.

    Parameters
    ----------
    df : DataFrame with columns [G, Prob, Y].
    method : one of 'Statistical Parity', 'Equalized Odds',
             'Equalized Opportunity', 'Equalized Error Rate'.

    Returns
    -------
    Dict mapping group name -> optimal threshold.
    """
    if method not in POSTPROCESSING_METHODS:
        raise ValueError(f"Unknown method: {method}. Choose from {list(POSTPROCESSING_METHODS)}")

    groups = sorted(df[group_col].unique())
    penalty_fn = POSTPROCESSING_METHODS[method]
    return _optimize_thresholds(df, groups, penalty_fn, group_col, y_col, prob_col, penalty_weight)


def apply_thresholds(
    df: pd.DataFrame,
    thresholds: Dict[str, float],
    group_col: str = "G",
    prob_col: str = "Prob",
) -> np.ndarray:
    """Apply group-specific thresholds to produce new binary predictions.

    Returns an array of 0/1 predictions.
    """
    yhat_new = np.zeros(len(df))
    for g, thresh in thresholds.items():
        mask = (df[group_col] == g).values
        yhat_new[mask] = _apply_threshold(df.loc[mask, prob_col].values, thresh)
    return yhat_new


def evaluate_postprocessing(
    df: pd.DataFrame,
    methods: List[str],
    baseline_threshold: float = 0.5,
    group_col: str = "G",
    y_col: str = "Y",
    prob_col: str = "Prob",
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Run postprocessing and return metrics for baseline + each method.

    Returns
    -------
    metrics_df : DataFrame with columns [Method, Group, Metric, Value]
    thresholds_dict : {method_name: {group: threshold}}
    """
    groups = sorted(df[group_col].unique())
    all_rows = []
    all_thresholds = {}

    # Baseline (uniform threshold)
    baseline_thresholds = {g: baseline_threshold for g in groups}
    all_thresholds["Baseline"] = baseline_thresholds
    yhat_base = apply_thresholds(df, baseline_thresholds, group_col, prob_col)
    for g in groups:
        mask = (df[group_col] == g).values
        cc = confusion_counts(df.loc[mask, y_col].values, yhat_base[mask])
        for mname, mval in compute_all_metrics(cc).items():
            all_rows.append({"Method": "Baseline", "Group": g, "Metric": mname, "Value": mval})
    cc_all = confusion_counts(df[y_col].values, yhat_base)
    for mname, mval in compute_all_metrics(cc_all).items():
        all_rows.append({"Method": "Baseline", "Group": "Overall", "Metric": mname, "Value": mval})

    # Each postprocessing method
    for method in methods:
        thresholds = find_fair_thresholds(df, method, group_col, y_col, prob_col)
        all_thresholds[method] = thresholds
        yhat_new = apply_thresholds(df, thresholds, group_col, prob_col)
        for g in groups:
            mask = (df[group_col] == g).values
            cc = confusion_counts(df.loc[mask, y_col].values, yhat_new[mask])
            for mname, mval in compute_all_metrics(cc).items():
                all_rows.append({"Method": method, "Group": g, "Metric": mname, "Value": mval})
        cc_all = confusion_counts(df[y_col].values, yhat_new)
        for mname, mval in compute_all_metrics(cc_all).items():
            all_rows.append({"Method": method, "Group": "Overall", "Metric": mname, "Value": mval})

    return pd.DataFrame(all_rows), all_thresholds
