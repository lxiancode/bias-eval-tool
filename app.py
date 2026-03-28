"""
Streamlit web application for evaluating algorithmic bias.

A Python re-implementation of the RAND Tool for Evaluating Algorithmic Bias
(originally an R Shiny app). Provides two main tabs:

    1. Assessment — compare fairness and overall performance metrics across
       up to 5 models, with bootstrapped 95% CIs. Supports both fixed group
       labels and probabilistic (BISG) group membership with sensitivity analysis.

    2. Correction: Post-Processing — apply postprocessing methods (statistical
       parity, equalized odds, equalized opportunity, equalized error rate) to
       find group-specific thresholds that minimize performance differences.

Reference:
    Snoke & Martino, "The RAND Tool for Evaluating Algorithmic Bias: A User Guide"
    https://github.com/RANDCorporation/evaluating-algorithmic-bias
"""

import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metrics import (
    SUBGROUP_METRICS,
    OVERALL_METRICS,
    detect_group_format,
    get_group_prob_cols,
    compute_group_metrics_fixed,
    compute_group_metrics_weighted,
)
from bootstrap import bootstrap_metrics_fixed, bootstrap_metrics_weighted
from sensitivity import (
    apply_sensitivity_analysis,
    compute_group_proportions_from_prob_cols,
)
from correction import (
    POSTPROCESSING_METHODS,
    evaluate_postprocessing,
)
from visualization import (
    forest_plot,
    difference_plot,
    overall_metric_plot,
    threshold_plot,
    postprocessing_comparison_plot,
    METHOD_COLORS,
)


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Algorithmic Bias Evaluation Tool",
    page_icon="⚖️",
    layout="wide",
)

st.title("Algorithmic Bias Evaluation Tool")
st.caption(
    "A Python re-implementation of the "
    "[RAND Tool for Evaluating Algorithmic Bias]"
    "(https://github.com/RANDCorporation/evaluating-algorithmic-bias). "
    "Reference: Snoke & Martino (2025)."
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_about, tab_assess, tab_correct = st.tabs(["About", "Assessment", "Correction: Post-Processing"])


# ============================= ABOUT TAB ==================================

with tab_about:
    st.header("About This Tool")
    st.markdown("""
This tool helps you **assess and correct** performance differences in binary
predictive algorithms across demographic or other groups.

**Assessment tab** — Upload one to five model output files. The tool computes
group-level performance metrics (Table 1 from the user guide) with 95%
bootstrapped confidence intervals. If group probabilities are provided
instead of fixed labels, a sensitivity analysis is available to characterize
potential bias from imputed group membership.

**Correction: Post-Processing tab** — Upload a single model's output. Select
one or more postprocessing methods and the tool will find group-specific
classification thresholds that minimize fairness violations while
maximizing overall accuracy.

---

**Input data format**

*Fixed groups:* CSV with columns `G` (group label), `Prob` (predicted
probability), `Yhat` (binary prediction 0/1), `Y` (true outcome 0/1).

*Probabilistic groups:* CSV with columns `G_<groupname>` (one per group,
values are probabilities summing to 1), `Prob`, `Yhat`, `Y`.

---

**Performance metrics**

| Metric | Formula |
|--------|---------|
| False Negative Rate | FN / (FN + TP) |
| False Positive Rate | FP / (FP + TN) |
| True Negative Rate | TN / (TN + FP) |
| True Positive Rate | TP / (TP + FN) |
| Negative Predictive Value | TN / (TN + FN) |
| Positive Predictive Value | TP / (TP + FP) |
| Selection Rate | (TP + FP) / N |
| Error Rate | (FP + FN) / N |

**Postprocessing methods**

| Method | Constraint |
|--------|-----------|
| Statistical Parity | Equal selection rate across groups |
| Equalized Odds | Equal TPR and FPR across groups |
| Equalized Opportunity | Equal TPR across groups |
| Equalized Error Rate | Equal FPR and FNR across groups |
""")


# ========================== ASSESSMENT TAB ================================

with tab_assess:
    st.header("Comparing Performance Among Models and Groups")
    st.markdown(
        "Upload model output files and choose metrics to compare. "
        "If group probability columns are present, additional sensitivity "
        "analysis options will appear."
    )

    # --- Sidebar-like controls in columns ---
    col_ctrl, col_viz = st.columns([1, 3])

    with col_ctrl:
        st.subheader("Settings")

        n_models = st.radio(
            "How many models will you compare?",
            options=[1, 2, 3, 4, 5],
            index=0,
            horizontal=True,
        )

        # File uploads
        model_files = {}
        model_dfs = {}
        for i in range(1, n_models + 1):
            f = st.file_uploader(f"Model {i}", type=["csv"], key=f"assess_model_{i}")
            if f is not None:
                model_files[f"Model {i}"] = f
                model_dfs[f"Model {i}"] = pd.read_csv(f)

        subgroup_metric = st.selectbox("Subgroup Performance Metric", SUBGROUP_METRICS, index=3)
        overall_metric = st.selectbox("Overall Performance Metric", OVERALL_METRICS)

        compare_by = st.radio("Compare by", ["Models", "Groups"], index=1, horizontal=True)

        n_boot = st.number_input("Bootstrap samples", min_value=50, max_value=5000, value=500, step=50)

        # Difference from reference group
        show_diff = st.checkbox("Show difference from a reference group", value=False)
        ref_group = None

        # Sensitivity analysis (only if prob groups detected)
        show_sensitivity = False
        eps_range = (0.0, 0.0)
        eps_p_range = (0.0, 0.0)
        error_type = "relative"
        group_proportions = {}

    # --- Compute metrics ---
    with col_viz:
        if not model_dfs:
            st.info("Upload at least one model file (CSV) to get started.")
        else:
            all_metrics = []
            fmt = None

            for model_name, df in model_dfs.items():
                fmt = detect_group_format(df)

                if fmt == "fixed":
                    m = bootstrap_metrics_fixed(df, n_boot=n_boot)
                elif fmt == "prob":
                    cols = get_group_prob_cols(df)
                    m = bootstrap_metrics_weighted(df, cols, n_boot=n_boot)
                else:
                    st.error(f"Cannot detect group format for {model_name}. Need 'G' or 'G_*' columns.")
                    continue

                m["Model"] = model_name
                all_metrics.append(m)

            if all_metrics:
                metrics_df = pd.concat(all_metrics, ignore_index=True)
                groups_in_data = [g for g in metrics_df["Group"].unique() if g != "Overall"]

                # Reference group selector
                with col_ctrl:
                    if show_diff and groups_in_data:
                        ref_group = st.selectbox("Reference group", groups_in_data)

                    # Sensitivity analysis controls (prob groups only)
                    if fmt == "prob":
                        st.markdown("---")
                        st.subheader("Sensitivity Analysis")
                        show_sensitivity = st.checkbox("Enable sensitivity analysis", value=False)
                        if show_sensitivity:
                            error_type = st.radio(
                                "Error type",
                                ["Relative (to group proportions)", "Absolute"],
                                index=0,
                            )
                            error_type = "relative" if "Relative" in error_type else "absolute"

                            eps_min = st.slider("ε min", -0.5, 0.5, 0.0, 0.01, key="eps_min")
                            eps_max = st.slider("ε max", -0.5, 0.5, 0.1, 0.01, key="eps_max")
                            eps_range = (eps_min, eps_max)

                            eps_p_min = st.slider("ε' min", -0.5, 0.5, 0.0, 0.01, key="eps_p_min")
                            eps_p_max = st.slider("ε' max", -0.5, 0.5, 0.1, 0.01, key="eps_p_max")
                            eps_p_range = (eps_p_min, eps_p_max)

                            st.markdown("**Group proportions (ε'')**")
                            # Use first model's data for proportions
                            first_df = list(model_dfs.values())[0]
                            prob_cols = get_group_prob_cols(first_df)
                            auto_props = compute_group_proportions_from_prob_cols(first_df, prob_cols)
                            group_proportions = {}
                            for gname, default_val in auto_props.items():
                                group_proportions[gname] = st.number_input(
                                    f"{gname}",
                                    min_value=0.0,
                                    max_value=1.0,
                                    value=float(round(default_val, 4)),
                                    step=0.01,
                                    key=f"prop_{gname}",
                                )

                # Apply sensitivity if enabled
                if show_sensitivity and group_proportions:
                    metrics_df = apply_sensitivity_analysis(
                        metrics_df, eps_range, eps_p_range, group_proportions, error_type
                    )

                # --- Plots ---
                model_names = list(model_dfs.keys())

                # Subgroup metric forest plot
                st.subheader(f"{subgroup_metric} by Group")
                fig_sub = forest_plot(
                    metrics_df,
                    subgroup_metric,
                    title=f"{subgroup_metric} by Group",
                    model_names=model_names,
                    show_bias_range=show_sensitivity,
                )
                st.plotly_chart(fig_sub, width='stretch')

                # Overall metric plot
                st.subheader(f"Overall {overall_metric}")
                fig_overall = overall_metric_plot(metrics_df, overall_metric)
                st.plotly_chart(fig_overall, width='stretch')

                # Difference plot
                if show_diff and ref_group:
                    st.subheader(f"Difference in {subgroup_metric} from {ref_group}")
                    fig_diff = difference_plot(metrics_df, subgroup_metric, ref_group)
                    st.plotly_chart(fig_diff, width='stretch')

                # Raw metrics table
                with st.expander("View raw metrics"):
                    display_cols = ["Model", "Group", "Metric", "Value", "CI_Lower", "CI_Upper"]
                    if "Corrected_Lower" in metrics_df.columns:
                        display_cols += ["Bias_Lower", "Bias_Upper", "Corrected_Lower", "Corrected_Upper"]
                    st.dataframe(
                        metrics_df[
                            metrics_df["Metric"].isin([subgroup_metric, overall_metric])
                        ][[c for c in display_cols if c in metrics_df.columns]].round(4),
                        width='stretch',
                    )


# ======================== CORRECTION TAB ==================================

with tab_correct:
    st.header("Correction: Post-Processing")
    st.markdown(
        "Upload a single model's output and select postprocessing methods. "
        "The tool will find group-specific thresholds that enforce the "
        "selected fairness criteria."
    )

    col_ctrl2, col_viz2 = st.columns([1, 3])

    with col_ctrl2:
        st.subheader("Settings")
        pp_file = st.file_uploader("Upload data", type=["csv"], key="pp_file")
        baseline_threshold = st.number_input(
            "Model's original threshold", min_value=0.01, max_value=0.99,
            value=0.5, step=0.01,
        )
        selected_methods = st.multiselect(
            "Select Post-Processing Methods",
            list(POSTPROCESSING_METHODS.keys()),
            default=["Statistical Parity"],
        )
        pp_subgroup_metric = st.selectbox(
            "Subgroup Performance Metric",
            SUBGROUP_METRICS,
            index=3,
            key="pp_sub_metric",
        )
        pp_overall_metric = st.selectbox(
            "Overall Performance Metric",
            OVERALL_METRICS,
            key="pp_overall_metric",
        )

    with col_viz2:
        if pp_file is None:
            st.info("Upload a CSV file to get started.")
        elif not selected_methods:
            st.warning("Select at least one postprocessing method.")
        else:
            pp_df = pd.read_csv(pp_file)
            pp_fmt = detect_group_format(pp_df)

            if pp_fmt != "fixed":
                st.warning(
                    "Post-processing currently supports fixed group labels only. "
                    "Please provide a 'G' column."
                )
            elif "Prob" not in pp_df.columns:
                st.error("The data must include a 'Prob' column (predicted probabilities).")
            else:
                with st.spinner("Optimizing thresholds..."):
                    pp_metrics_df, thresholds_dict = evaluate_postprocessing(
                        pp_df,
                        selected_methods,
                        baseline_threshold=baseline_threshold,
                    )

                # --- Threshold plot ---
                st.subheader("Group Thresholds")
                fig_thresh = threshold_plot(pp_df, thresholds_dict)
                st.plotly_chart(fig_thresh, width='stretch')

                # Display thresholds table
                st.markdown("**Optimized thresholds:**")
                thresh_rows = []
                for method, gthresh in thresholds_dict.items():
                    for g, t in gthresh.items():
                        thresh_rows.append({"Method": method, "Group": g, "Threshold": round(t, 4)})
                st.dataframe(pd.DataFrame(thresh_rows), width='stretch')

                # --- Subgroup metric comparison ---
                st.subheader(f"{pp_subgroup_metric} by Group and Method")
                fig_pp = postprocessing_comparison_plot(pp_metrics_df, pp_subgroup_metric)
                st.plotly_chart(fig_pp, width='stretch')

                # --- Overall metric comparison ---
                st.subheader(f"Overall {pp_overall_metric} by Method")
                overall_pp = pp_metrics_df[
                    (pp_metrics_df["Metric"] == pp_overall_metric) &
                    (pp_metrics_df["Group"] == "Overall")
                ]
                if not overall_pp.empty:
                    fig_ov = go.Figure(go.Bar(
                        x=overall_pp["Method"],
                        y=overall_pp["Value"],
                        marker_color=[
                            METHOD_COLORS.get(m, "#999") for m in overall_pp["Method"]
                        ],
                    ))
                    fig_ov.update_layout(
                        yaxis_title=pp_overall_metric,
                        height=350,
                    )
                    st.plotly_chart(fig_ov, width='stretch')

                # Download corrected data
                st.markdown("---")
                st.subheader("Download Corrected Data")
                download_method = st.selectbox(
                    "Select method for download",
                    ["Baseline"] + selected_methods,
                    key="download_method",
                )
                if download_method in thresholds_dict:
                    from correction import apply_thresholds as apply_thresh
                    corrected_yhat = apply_thresh(pp_df, thresholds_dict[download_method])
                    download_df = pp_df.copy()
                    download_df["Yhat_corrected"] = corrected_yhat.astype(int)
                    csv_data = download_df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV with corrected predictions",
                        data=csv_data,
                        file_name=f"corrected_{download_method.lower().replace(' ', '_')}.csv",
                        mime="text/csv",
                    )

                # Raw metrics table
                with st.expander("View raw metrics"):
                    st.dataframe(
                        pp_metrics_df[
                            pp_metrics_df["Metric"].isin([pp_subgroup_metric, pp_overall_metric])
                        ].round(4),
                        width='stretch',
                    )
