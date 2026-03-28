"""
Sensitivity analysis for bias in weighted group-level estimates.

Implements the bias expression from the RAND Tool user guide (Wastvedt et al., 2024):

    Bias[v_W(a)] = (1 - v_W(a)) * v_hat * epsilon - v_W(a) * (1 - v_hat) * epsilon'
                   ---------------------------------------------------------------
                                           epsilon''

where:
    epsilon  = E[pi_a - I(A=a) | h1*h2 = 1]
    epsilon' = E[pi_a - I(A=a) | h1*(1-h2) = 1]
    epsilon''= E[I(A=a) | h1 = 1]

The sensitivity parameters allow users to characterize a plausible range for
the bias of any weighted performance metric.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


def compute_bias_range(
    v_w: float,
    v_hat: float,
    epsilon_range: Tuple[float, float],
    epsilon_prime_range: Tuple[float, float],
    epsilon_double_prime: float,
) -> Tuple[float, float]:
    """Compute the range of possible bias for a weighted metric estimate.

    Parameters
    ----------
    v_w : float
        The weighted metric estimate (e.g., weighted FPR for a group).
    v_hat : float
        The overall (unweighted) metric estimate, using h1 and h2 from
        the metric definition. In practice this is the metric computed
        on the relevant subpopulation.
    epsilon_range : (float, float)
        Min and max values of epsilon (error in group probabilities
        for individuals where h1*h2=1).
    epsilon_prime_range : (float, float)
        Min and max values of epsilon' (error in group probabilities
        for individuals where h1*(1-h2)=1).
    epsilon_double_prime : float
        The expected group proportion among the relevant subpopulation
        (epsilon'' = E[I(A=a) | h1=1]).

    Returns
    -------
    (bias_lower, bias_upper) : range of the additive bias.
    """
    if epsilon_double_prime == 0:
        return (np.nan, np.nan)

    biases = []
    for eps in epsilon_range:
        for eps_p in epsilon_prime_range:
            numerator = (1 - v_w) * v_hat * eps - v_w * (1 - v_hat) * eps_p
            bias = numerator / epsilon_double_prime
            biases.append(bias)

    return (min(biases), max(biases))


def compute_corrected_range(
    v_w: float,
    bias_range: Tuple[float, float],
) -> Tuple[float, float]:
    """Compute the corrected metric range: v_true in [v_w - bias_upper, v_w - bias_lower].

    Since Bias = v_w - v_true, we have v_true = v_w - Bias.
    """
    return (v_w - bias_range[1], v_w - bias_range[0])


def apply_sensitivity_analysis(
    metrics_df: pd.DataFrame,
    epsilon_range: Tuple[float, float],
    epsilon_prime_range: Tuple[float, float],
    group_proportions: Dict[str, float],
    error_type: str = "relative",
) -> pd.DataFrame:
    """Apply sensitivity analysis to a metrics DataFrame.

    Parameters
    ----------
    metrics_df : DataFrame with columns [Group, Metric, Value, CI_Lower, CI_Upper].
    epsilon_range : (min, max) for epsilon parameter.
    epsilon_prime_range : (min, max) for epsilon' parameter.
    group_proportions : dict mapping group name -> epsilon'' (sub-population proportion).
        For the "fixed" case, these can be computed from the data.
        For relative error mode, epsilon and epsilon' are multiplied by the group proportion.
    error_type : 'absolute' or 'relative'. If 'relative', the epsilon values
        are interpreted as relative to the group proportions.

    Returns
    -------
    DataFrame with additional columns: Bias_Lower, Bias_Upper, Corrected_Lower, Corrected_Upper
    """
    results = []
    for _, row in metrics_df.iterrows():
        group = row["Group"]
        if group == "Overall" or group not in group_proportions:
            results.append({
                **row.to_dict(),
                "Bias_Lower": 0.0,
                "Bias_Upper": 0.0,
                "Corrected_Lower": row.get("CI_Lower", row["Value"]),
                "Corrected_Upper": row.get("CI_Upper", row["Value"]),
            })
            continue

        eps_dp = group_proportions[group]

        # Adjust epsilon ranges based on error type
        if error_type == "relative":
            adj_eps_range = (epsilon_range[0] * eps_dp, epsilon_range[1] * eps_dp)
            adj_eps_p_range = (epsilon_prime_range[0] * eps_dp, epsilon_prime_range[1] * eps_dp)
        else:
            adj_eps_range = epsilon_range
            adj_eps_p_range = epsilon_prime_range

        v_w = row["Value"]
        # For the bias formula, v_hat is the overall metric, but since we
        # compute it per-metric, we use the same value as a reasonable proxy.
        # In the full implementation, v_hat would be the metric computed on
        # the h1-relevant subpopulation.
        v_hat = v_w  # Simplification; see note above

        bias_range = compute_bias_range(v_w, v_hat, adj_eps_range, adj_eps_p_range, eps_dp)
        corrected = compute_corrected_range(v_w, bias_range)

        # Widen the CI to include both sampling uncertainty and bias
        ci_lower = row.get("CI_Lower", v_w)
        ci_upper = row.get("CI_Upper", v_w)

        results.append({
            **row.to_dict(),
            "Bias_Lower": bias_range[0],
            "Bias_Upper": bias_range[1],
            "Corrected_Lower": min(ci_lower, corrected[0]),
            "Corrected_Upper": max(ci_upper, corrected[1]),
        })

    return pd.DataFrame(results)


def compute_group_proportions_from_prob_cols(
    df: pd.DataFrame,
    group_prob_cols: List[str],
    y_col: str = "Y",
) -> Dict[str, float]:
    """Estimate epsilon'' (group proportion within the relevant subpopulation).

    For simplicity, we estimate this as the mean of each group probability
    column (i.e., the expected proportion of the population in each group).
    """
    proportions = {}
    for col in group_prob_cols:
        gname = col.replace("G_", "")
        proportions[gname] = df[col].mean()
    return proportions
