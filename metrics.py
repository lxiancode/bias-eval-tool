"""
Core metrics computation for evaluating algorithmic bias.

Implements the 8 binary prediction group-level performance metrics from Table 1
of the RAND Tool user guide, for both fixed group labels and probabilistic
(weighted) group membership.

Reference: Snoke & Martino, "The RAND Tool for Evaluating Algorithmic Bias: A User Guide"
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Confusion matrix helpers
# ---------------------------------------------------------------------------

def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute TP, FP, TN, FN counts from binary arrays."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tp = np.sum(y_true * y_pred)
    fp = np.sum((1 - y_true) * y_pred)
    tn = np.sum((1 - y_true) * (1 - y_pred))
    fn = np.sum(y_true * (1 - y_pred))
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def weighted_confusion_counts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
) -> Dict[str, float]:
    """Compute weighted TP, FP, TN, FN using group membership probabilities.

    weights[i] = P(A_i = a | Z_i), the probability that individual i belongs
    to the group of interest.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    w = np.asarray(weights, dtype=float)
    tp = np.sum(w * y_true * y_pred)
    fp = np.sum(w * (1 - y_true) * y_pred)
    tn = np.sum(w * (1 - y_true) * (1 - y_pred))
    fn = np.sum(w * y_true * (1 - y_pred))
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


# ---------------------------------------------------------------------------
# Individual metric functions (from Table 1)
# ---------------------------------------------------------------------------

def _safe_div(num: float, den: float) -> float:
    """Division that returns NaN when denominator is zero."""
    return num / den if den != 0 else np.nan


def false_negative_rate(cc: Dict[str, float]) -> float:
    """FNR = FN / (FN + TP)  — h1=Y, h2=1-Yhat"""
    return _safe_div(cc["FN"], cc["FN"] + cc["TP"])


def false_positive_rate(cc: Dict[str, float]) -> float:
    """FPR = FP / (FP + TN)  — h1=1-Y, h2=Yhat"""
    return _safe_div(cc["FP"], cc["FP"] + cc["TN"])


def true_negative_rate(cc: Dict[str, float]) -> float:
    """TNR = TN / (TN + FP)  — h1=1-Y, h2=1-Yhat"""
    return _safe_div(cc["TN"], cc["TN"] + cc["FP"])


def true_positive_rate(cc: Dict[str, float]) -> float:
    """TPR = TP / (TP + FN)  — h1=Y, h2=Yhat"""
    return _safe_div(cc["TP"], cc["TP"] + cc["FN"])


def negative_predictive_value(cc: Dict[str, float]) -> float:
    """NPV = TN / (TN + FN)  — h1=1-Yhat, h2=1-Y"""
    return _safe_div(cc["TN"], cc["TN"] + cc["FN"])


def positive_predictive_value(cc: Dict[str, float]) -> float:
    """PPV = TP / (TP + FP)  — h1=Yhat, h2=Y"""
    return _safe_div(cc["TP"], cc["TP"] + cc["FP"])


def selection_rate(cc: Dict[str, float]) -> float:
    """SR = (TP + FP) / N  — h1=1, h2=Yhat"""
    n = cc["TP"] + cc["FP"] + cc["TN"] + cc["FN"]
    return _safe_div(cc["TP"] + cc["FP"], n)


def error_rate(cc: Dict[str, float]) -> float:
    """ER = (FP + FN) / N  — h1=1, h2=I(Y!=Yhat)"""
    n = cc["TP"] + cc["FP"] + cc["TN"] + cc["FN"]
    return _safe_div(cc["FP"] + cc["FN"], n)


def accuracy(cc: Dict[str, float]) -> float:
    """Accuracy = (TP + TN) / N"""
    n = cc["TP"] + cc["FP"] + cc["TN"] + cc["FN"]
    return _safe_div(cc["TP"] + cc["TN"], n)


# Registry mapping metric names to functions
METRIC_FUNCTIONS = {
    "False Negative Rate": false_negative_rate,
    "False Positive Rate": false_positive_rate,
    "True Negative Rate": true_negative_rate,
    "True Positive Rate": true_positive_rate,
    "Negative Predictive Value": negative_predictive_value,
    "Positive Predictive Value": positive_predictive_value,
    "Selection Rate": selection_rate,
    "Error Rate": error_rate,
    "Accuracy": accuracy,
}

# Subgroup-level metrics (the 8 from Table 1)
SUBGROUP_METRICS = [
    "False Negative Rate",
    "False Positive Rate",
    "True Negative Rate",
    "True Positive Rate",
    "Negative Predictive Value",
    "Positive Predictive Value",
    "Selection Rate",
    "Error Rate",
]

# Overall performance metrics
OVERALL_METRICS = ["Accuracy", "Error Rate", "Selection Rate"]


# ---------------------------------------------------------------------------
# High-level metric computation
# ---------------------------------------------------------------------------

def compute_all_metrics(cc: Dict[str, float]) -> Dict[str, float]:
    """Compute all registered metrics from confusion counts."""
    return {name: fn(cc) for name, fn in METRIC_FUNCTIONS.items()}


def compute_group_metrics_fixed(
    df: pd.DataFrame,
    group_col: str = "G",
    y_col: str = "Y",
    yhat_col: str = "Yhat",
) -> pd.DataFrame:
    """Compute all metrics for each group when group labels are fixed.

    Parameters
    ----------
    df : DataFrame with columns [G, Y, Yhat] (and optionally Prob).
    group_col, y_col, yhat_col : column names.

    Returns
    -------
    DataFrame with columns: Group, Metric, Value
    """
    rows = []
    groups = sorted(df[group_col].unique())
    for g in groups:
        mask = df[group_col] == g
        cc = confusion_counts(df.loc[mask, y_col].values, df.loc[mask, yhat_col].values)
        metrics = compute_all_metrics(cc)
        for metric_name, value in metrics.items():
            rows.append({"Group": g, "Metric": metric_name, "Value": value})

    # Overall (all groups combined)
    cc_all = confusion_counts(df[y_col].values, df[yhat_col].values)
    metrics_all = compute_all_metrics(cc_all)
    for metric_name, value in metrics_all.items():
        rows.append({"Group": "Overall", "Metric": metric_name, "Value": value})

    return pd.DataFrame(rows)


def compute_group_metrics_weighted(
    df: pd.DataFrame,
    group_prob_cols: List[str],
    y_col: str = "Y",
    yhat_col: str = "Yhat",
) -> pd.DataFrame:
    """Compute all metrics using weighted estimators (probabilistic groups).

    Parameters
    ----------
    df : DataFrame with group probability columns, Y, Yhat.
    group_prob_cols : list of column names like ['G_BISGwhite', 'G_BISGblack', ...].
    y_col, yhat_col : column names for outcome and prediction.

    Returns
    -------
    DataFrame with columns: Group, Metric, Value
    """
    rows = []
    y = df[y_col].values
    yhat = df[yhat_col].values

    for col in group_prob_cols:
        group_name = col.replace("G_", "")
        w = df[col].values
        cc = weighted_confusion_counts(y, yhat, w)
        metrics = compute_all_metrics(cc)
        for metric_name, value in metrics.items():
            rows.append({"Group": group_name, "Metric": metric_name, "Value": value})

    # Overall (unweighted, all individuals)
    cc_all = confusion_counts(y, yhat)
    metrics_all = compute_all_metrics(cc_all)
    for metric_name, value in metrics_all.items():
        rows.append({"Group": "Overall", "Metric": metric_name, "Value": value})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Detect input format
# ---------------------------------------------------------------------------

def detect_group_format(df: pd.DataFrame) -> str:
    """Detect whether data uses fixed groups ('fixed') or probability columns ('prob').

    Returns 'fixed' if a column named 'G' exists, 'prob' if columns matching
    'G_*' exist, or 'unknown'.
    """
    if "G" in df.columns:
        return "fixed"
    prob_cols = [c for c in df.columns if c.startswith("G_")]
    if len(prob_cols) >= 2:
        return "prob"
    return "unknown"


def get_group_prob_cols(df: pd.DataFrame) -> List[str]:
    """Return sorted list of group probability column names."""
    return sorted([c for c in df.columns if c.startswith("G_")])
