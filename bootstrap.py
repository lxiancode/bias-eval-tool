"""
Bootstrap confidence intervals for fairness metrics.

Provides 95% CIs by resampling rows of the dataset and recomputing
group-level metrics on each bootstrap sample.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from metrics import (
    confusion_counts,
    weighted_confusion_counts,
    compute_all_metrics,
    detect_group_format,
    get_group_prob_cols,
)


def bootstrap_metrics_fixed(
    df: pd.DataFrame,
    group_col: str = "G",
    y_col: str = "Y",
    yhat_col: str = "Yhat",
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap CIs for group-level metrics with fixed group labels.

    Returns DataFrame with columns: Group, Metric, Value, CI_Lower, CI_Upper
    """
    rng = np.random.RandomState(seed)
    n = len(df)
    groups = sorted(df[group_col].unique())

    # Collect bootstrap samples
    boot_results = []  # list of dicts: {(group, metric): value}
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        sample = df.iloc[idx]
        sample_metrics = {}
        for g in groups:
            mask = sample[group_col] == g
            sub = sample.loc[mask]
            if len(sub) == 0:
                continue
            cc = confusion_counts(sub[y_col].values, sub[yhat_col].values)
            for name, val in compute_all_metrics(cc).items():
                sample_metrics[(g, name)] = val
        # Overall
        cc_all = confusion_counts(sample[y_col].values, sample[yhat_col].values)
        for name, val in compute_all_metrics(cc_all).items():
            sample_metrics[("Overall", name)] = val
        boot_results.append(sample_metrics)

    # Compute point estimates
    point_est = {}
    for g in groups:
        mask = df[group_col] == g
        cc = confusion_counts(df.loc[mask, y_col].values, df.loc[mask, yhat_col].values)
        for name, val in compute_all_metrics(cc).items():
            point_est[(g, name)] = val
    cc_all = confusion_counts(df[y_col].values, df[yhat_col].values)
    for name, val in compute_all_metrics(cc_all).items():
        point_est[("Overall", name)] = val

    # Aggregate bootstrap distributions
    rows = []
    for key, point_val in point_est.items():
        boot_vals = [b.get(key, np.nan) for b in boot_results]
        boot_vals = [v for v in boot_vals if not np.isnan(v)]
        if len(boot_vals) >= 2:
            ci_lower = np.percentile(boot_vals, 100 * alpha / 2)
            ci_upper = np.percentile(boot_vals, 100 * (1 - alpha / 2))
        else:
            ci_lower = ci_upper = np.nan
        rows.append({
            "Group": key[0],
            "Metric": key[1],
            "Value": point_val,
            "CI_Lower": ci_lower,
            "CI_Upper": ci_upper,
        })

    return pd.DataFrame(rows)


def bootstrap_metrics_weighted(
    df: pd.DataFrame,
    group_prob_cols: List[str],
    y_col: str = "Y",
    yhat_col: str = "Yhat",
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap CIs for group-level metrics with probabilistic group membership.

    Returns DataFrame with columns: Group, Metric, Value, CI_Lower, CI_Upper
    """
    rng = np.random.RandomState(seed)
    n = len(df)

    boot_results = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        sample = df.iloc[idx]
        y = sample[y_col].values
        yhat = sample[yhat_col].values
        sample_metrics = {}
        for col in group_prob_cols:
            gname = col.replace("G_", "")
            w = sample[col].values
            cc = weighted_confusion_counts(y, yhat, w)
            for name, val in compute_all_metrics(cc).items():
                sample_metrics[(gname, name)] = val
        # Overall
        cc_all = confusion_counts(y, yhat)
        for name, val in compute_all_metrics(cc_all).items():
            sample_metrics[("Overall", name)] = val
        boot_results.append(sample_metrics)

    # Point estimates
    y = df[y_col].values
    yhat = df[yhat_col].values
    point_est = {}
    for col in group_prob_cols:
        gname = col.replace("G_", "")
        w = df[col].values
        cc = weighted_confusion_counts(y, yhat, w)
        for name, val in compute_all_metrics(cc).items():
            point_est[(gname, name)] = val
    cc_all = confusion_counts(y, yhat)
    for name, val in compute_all_metrics(cc_all).items():
        point_est[("Overall", name)] = val

    rows = []
    for key, point_val in point_est.items():
        boot_vals = [b.get(key, np.nan) for b in boot_results]
        boot_vals = [v for v in boot_vals if not np.isnan(v)]
        if len(boot_vals) >= 2:
            ci_lower = np.percentile(boot_vals, 100 * alpha / 2)
            ci_upper = np.percentile(boot_vals, 100 * (1 - alpha / 2))
        else:
            ci_lower = ci_upper = np.nan
        rows.append({
            "Group": key[0],
            "Metric": key[1],
            "Value": point_val,
            "CI_Lower": ci_lower,
            "CI_Upper": ci_upper,
        })

    return pd.DataFrame(rows)


def bootstrap_metrics(
    df: pd.DataFrame,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Auto-detect format and compute bootstrapped metrics."""
    fmt = detect_group_format(df)
    if fmt == "fixed":
        return bootstrap_metrics_fixed(df, n_boot=n_boot, alpha=alpha, seed=seed)
    elif fmt == "prob":
        cols = get_group_prob_cols(df)
        return bootstrap_metrics_weighted(df, cols, n_boot=n_boot, alpha=alpha, seed=seed)
    else:
        raise ValueError("Cannot detect group format. Need column 'G' or 'G_*' columns.")
