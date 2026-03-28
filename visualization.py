"""
Visualization module for the Algorithmic Bias Evaluation Tool.

Creates interactive Plotly figures matching the visual style of the
original RAND R Shiny tool:
    - Forest plots (dot + CI error bars) for group-level metrics
    - Difference-from-reference-group plots
    - Threshold distribution plots for post-processing results
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

GROUP_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]

METHOD_COLORS = {
    "Baseline": "#333333",
    "Statistical Parity": "#1f77b4",
    "Equalized Odds": "#ff7f0e",
    "Equalized Opportunity": "#2ca02c",
    "Equalized Error Rate": "#d62728",
}


def _get_color(idx: int) -> str:
    return GROUP_COLORS[idx % len(GROUP_COLORS)]


# ---------------------------------------------------------------------------
# Forest plot: group metrics with CIs
# ---------------------------------------------------------------------------

def forest_plot(
    metrics_df: pd.DataFrame,
    metric_name: str,
    title: str = "",
    group_by: str = "Groups",
    model_names: Optional[List[str]] = None,
    show_bias_range: bool = False,
) -> go.Figure:
    """Create a horizontal forest plot (dot + error bar) for a single metric.

    Parameters
    ----------
    metrics_df : DataFrame with columns [Group, Metric, Value, CI_Lower, CI_Upper]
        and optionally [Model, Corrected_Lower, Corrected_Upper].
    metric_name : which metric to display.
    group_by : 'Groups' (y-axis = model, faceted by group) or 'Models' (y-axis = group, faceted by model).
    model_names : if multiple models, list of model name labels.
    show_bias_range : if True, also draw thicker bars for Corrected_Lower/Corrected_Upper.
    """
    subset = metrics_df[metrics_df["Metric"] == metric_name].copy()
    if subset.empty:
        fig = go.Figure()
        fig.update_layout(title=f"No data for metric: {metric_name}")
        return fig

    groups = [g for g in subset["Group"].unique() if g != "Overall"]
    has_model = "Model" in subset.columns

    fig = go.Figure()

    if has_model and model_names and len(model_names) > 1:
        # Multi-model comparison
        for i, g in enumerate(groups):
            g_data = subset[subset["Group"] == g]
            fig.add_trace(go.Scatter(
                x=g_data["Value"],
                y=g_data["Model"] if "Model" in g_data.columns else [g] * len(g_data),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(g_data["CI_Upper"] - g_data["Value"]).values,
                    arrayminus=(g_data["Value"] - g_data["CI_Lower"]).values,
                ),
                mode="markers",
                marker=dict(size=10, color=_get_color(i)),
                name=str(g),
            ))
            if show_bias_range and "Corrected_Lower" in g_data.columns:
                fig.add_trace(go.Scatter(
                    x=g_data["Value"],
                    y=g_data["Model"] if "Model" in g_data.columns else [g] * len(g_data),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=(g_data["Corrected_Upper"] - g_data["Value"]).values,
                        arrayminus=(g_data["Value"] - g_data["Corrected_Lower"]).values,
                    ),
                    mode="markers",
                    marker=dict(size=0, color=_get_color(i)),
                    line=dict(width=4),
                    showlegend=False,
                ))
    else:
        # Single model: groups on y-axis
        for i, g in enumerate(groups):
            g_data = subset[subset["Group"] == g]
            if g_data.empty:
                continue
            row = g_data.iloc[0]
            fig.add_trace(go.Scatter(
                x=[row["Value"]],
                y=[g],
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[row["CI_Upper"] - row["Value"]],
                    arrayminus=[row["Value"] - row["CI_Lower"]],
                ),
                mode="markers",
                marker=dict(size=10, color=_get_color(i)),
                name=str(g),
            ))
            if show_bias_range and "Corrected_Lower" in g_data.columns:
                fig.add_trace(go.Scatter(
                    x=[row["Value"]],
                    y=[g],
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[row["Corrected_Upper"] - row["Value"]],
                        arrayminus=[row["Value"] - row["Corrected_Lower"]],
                        thickness=4,
                        color=_get_color(i),
                    ),
                    mode="markers",
                    marker=dict(size=0, color=_get_color(i)),
                    showlegend=False,
                ))

    fig.update_layout(
        title=title or f"{metric_name} by Group",
        xaxis_title=metric_name,
        yaxis_title="",
        showlegend=True,
        height=max(300, 60 * len(groups)),
        margin=dict(l=150),
    )
    return fig


# ---------------------------------------------------------------------------
# Difference plot: differences from a reference group
# ---------------------------------------------------------------------------

def difference_plot(
    metrics_df: pd.DataFrame,
    metric_name: str,
    reference_group: str,
    title: str = "",
) -> go.Figure:
    """Show the difference in a metric between each group and a reference group.

    Parameters
    ----------
    metrics_df : DataFrame with columns [Group, Metric, Value, CI_Lower, CI_Upper].
    metric_name : metric to compare.
    reference_group : the group to subtract from all others.
    """
    subset = metrics_df[metrics_df["Metric"] == metric_name].copy()
    ref_row = subset[subset["Group"] == reference_group]
    if ref_row.empty:
        fig = go.Figure()
        fig.update_layout(title=f"Reference group '{reference_group}' not found")
        return fig

    ref_val = ref_row.iloc[0]["Value"]
    groups = [g for g in subset["Group"].unique() if g != "Overall" and g != reference_group]

    fig = go.Figure()
    for i, g in enumerate(groups):
        g_data = subset[subset["Group"] == g]
        if g_data.empty:
            continue
        row = g_data.iloc[0]
        diff = row["Value"] - ref_val
        # Approximate CI for difference (conservative)
        ci_width_g = (row["CI_Upper"] - row["CI_Lower"]) / 2
        ci_width_ref = (ref_row.iloc[0]["CI_Upper"] - ref_row.iloc[0]["CI_Lower"]) / 2
        ci_diff = np.sqrt(ci_width_g**2 + ci_width_ref**2)

        fig.add_trace(go.Scatter(
            x=[diff],
            y=[g],
            error_x=dict(type="data", symmetric=True, array=[ci_diff]),
            mode="markers",
            marker=dict(size=10, color=_get_color(i)),
            name=str(g),
        ))

    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=title or f"Difference in {metric_name} from {reference_group}",
        xaxis_title=f"Difference from {reference_group}",
        yaxis_title="",
        showlegend=True,
        height=max(300, 60 * len(groups)),
        margin=dict(l=150),
    )
    return fig


# ---------------------------------------------------------------------------
# Overall accuracy plot
# ---------------------------------------------------------------------------

def overall_metric_plot(
    metrics_df: pd.DataFrame,
    metric_name: str = "Accuracy",
    title: str = "",
) -> go.Figure:
    """Plot overall (all-group) metric, optionally across models."""
    subset = metrics_df[(metrics_df["Metric"] == metric_name) & (metrics_df["Group"] == "Overall")]
    if subset.empty:
        fig = go.Figure()
        fig.update_layout(title=f"No overall data for {metric_name}")
        return fig

    has_model = "Model" in subset.columns

    fig = go.Figure()
    for i, (_, row) in enumerate(subset.iterrows()):
        label = row.get("Model", "Model") if has_model else "Overall"
        fig.add_trace(go.Scatter(
            x=[row["Value"]],
            y=[label],
            error_x=dict(
                type="data",
                symmetric=False,
                array=[row["CI_Upper"] - row["Value"]],
                arrayminus=[row["Value"] - row["CI_Lower"]],
            ),
            mode="markers",
            marker=dict(size=12, color=_get_color(i)),
            name=str(label),
        ))

    fig.update_layout(
        title=title or f"Overall {metric_name}",
        xaxis_title=metric_name,
        yaxis_title="",
        showlegend=False,
        height=300,
        margin=dict(l=150),
    )
    return fig


# ---------------------------------------------------------------------------
# Threshold distribution plot for post-processing
# ---------------------------------------------------------------------------

def threshold_plot(
    df: pd.DataFrame,
    thresholds_dict: Dict[str, Dict[str, float]],
    group_col: str = "G",
    prob_col: str = "Prob",
    title: str = "Group Thresholds by Postprocessing Method",
) -> go.Figure:
    """Show predicted probability distributions with group-specific threshold lines.

    Creates one subplot per group, each showing a histogram of predicted
    probabilities overlaid with vertical lines for each method's threshold.
    """
    groups = sorted(df[group_col].unique())
    n_groups = len(groups)

    fig = make_subplots(
        rows=n_groups, cols=1,
        shared_xaxes=True,
        subplot_titles=[str(g) for g in groups],
        vertical_spacing=0.04,
    )

    for i, g in enumerate(groups):
        mask = df[group_col] == g
        probs = df.loc[mask, prob_col].values

        # Histogram of predicted probabilities
        fig.add_trace(
            go.Histogram(
                x=probs,
                nbinsx=40,
                marker_color="lightgray",
                opacity=0.7,
                showlegend=(i == 0),
                name="Distribution",
            ),
            row=i + 1, col=1,
        )

        # Vertical threshold lines for each method
        for method_name, group_thresholds in thresholds_dict.items():
            if g in group_thresholds:
                thresh = group_thresholds[g]
                color = METHOD_COLORS.get(method_name, "#000000")
                fig.add_vline(
                    x=thresh,
                    line_dash="solid" if method_name == "Baseline" else "dash",
                    line_color=color,
                    line_width=2,
                    row=i + 1, col=1,
                    annotation_text=f"{thresh:.2f}" if i == 0 else None,
                )

    # Add a legend trace for each method (invisible scatter for legend only)
    for method_name, color in METHOD_COLORS.items():
        if method_name in thresholds_dict:
            fig.add_trace(go.Scatter(
                x=[None], y=[None],
                mode="lines",
                line=dict(
                    color=color,
                    dash="solid" if method_name == "Baseline" else "dash",
                    width=2,
                ),
                name=method_name,
                showlegend=True,
            ))

    fig.update_layout(
        title=title,
        height=200 * n_groups,
        xaxis_title="Predicted Probability",
        showlegend=True,
        barmode="overlay",
    )
    return fig


# ---------------------------------------------------------------------------
# Post-processing metrics comparison plot
# ---------------------------------------------------------------------------

def postprocessing_comparison_plot(
    pp_metrics_df: pd.DataFrame,
    metric_name: str,
    title: str = "",
) -> go.Figure:
    """Compare a subgroup metric across postprocessing methods.

    Parameters
    ----------
    pp_metrics_df : DataFrame with columns [Method, Group, Metric, Value].
    metric_name : which metric to display.
    """
    subset = pp_metrics_df[pp_metrics_df["Metric"] == metric_name].copy()
    methods = subset["Method"].unique()
    groups = [g for g in subset["Group"].unique() if g != "Overall"]

    fig = go.Figure()
    for i, g in enumerate(groups):
        g_data = subset[subset["Group"] == g]
        fig.add_trace(go.Bar(
            x=[row["Method"] for _, row in g_data.iterrows()],
            y=[row["Value"] for _, row in g_data.iterrows()],
            name=str(g),
            marker_color=_get_color(i),
        ))

    fig.update_layout(
        title=title or f"{metric_name} by Group and Method",
        xaxis_title="Method",
        yaxis_title=metric_name,
        barmode="group",
        height=400,
    )
    return fig
