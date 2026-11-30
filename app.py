import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

BASE = PROJECT_ROOT / "results" / "final_integrated_analysis"
LOSO_BASE = PROJECT_ROOT / "results" / "loso_instability_transfer"

st.set_page_config(
    page_title="MADRAS Crowd Behaviour Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("MADRAS Crowd Behaviour Discovery & Forecasting")
st.caption(
    "Multiscale behavioural analysis, spatial exploration, temporal state "
    "forecasting and cross-sequence early-warning evaluation"
)


@st.cache_data
def load_data():
    states = pd.read_csv(os.path.join(BASE, "all_behaviour_states.csv"))
    distribution = pd.read_csv(
        os.path.join(BASE, "behaviour_state_distribution.csv")
    )
    transitions = pd.read_csv(
        os.path.join(BASE, "transition_probabilities.csv"),
        index_col=0
    )
    aggregate = pd.read_csv(
        os.path.join(BASE, "forecasting_aggregate_results.csv")
    )
    per_sequence = pd.read_csv(
        os.path.join(BASE, "forecasting_per_sequence_results.csv")
    )
    return states, distribution, transitions, aggregate, per_sequence



@st.cache_data
def load_loso_data():
    summary_path = LOSO_BASE / "loso_fold_summary.csv"
    calibration_path = (
        LOSO_BASE / "loso_component_calibration_diagnostics.csv"
    )
    events_path = LOSO_BASE / "loso_heldout_events.csv"
    warnings_path = (
        LOSO_BASE / "loso_heldout_warning_episodes.csv"
    )

    if not summary_path.exists():
        return None, None, None, None

    summary = pd.read_csv(summary_path)

    calibration = (
        pd.read_csv(calibration_path)
        if calibration_path.exists() else None
    )

    events = (
        pd.read_csv(events_path)
        if events_path.exists() else None
    )

    warnings = (
        pd.read_csv(warnings_path)
        if warnings_path.exists() else None
    )

    return summary, calibration, events, warnings



try:
    states, distribution, transitions, aggregate, per_sequence = load_data()
except Exception as e:
    st.error(f"Could not load the main experiment results: {e}")
    st.stop()

try:
    loso_summary, calibration, loso_events, loso_warnings = load_loso_data()
except Exception as e:
    loso_summary, calibration, loso_events, loso_warnings = None, None, None, None
    st.warning(f"LOSO early-warning files could not be loaded: {e}")

sequences = sorted(states["sequence_id"].unique())

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

st.sidebar.header("Dashboard controls")

selected_sequence = st.sidebar.selectbox(
    "Select recording",
    ["All recordings"] + sequences
)

if selected_sequence == "All recordings":
    data = states.copy()
else:
    data = states[states["sequence_id"] == selected_sequence].copy()

# ------------------------------------------------------------
# 1. OVERVIEW
# ------------------------------------------------------------

st.header("1. Research overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total observations", f"{len(states):,}")
c2.metric("Recordings", states["sequence_id"].nunique())
c3.metric("Behaviour states", "2")
c4.metric("Forecast horizons", "4")

st.markdown(
    """
    The framework discovers two recurring collective behavioural regimes:

    - **Faster, more-aligned:** higher movement speed and stronger directional coordination.
    - **Slower, less-aligned:** lower movement speed and weaker directional coordination.

    These are unsupervised behavioural categories, not ground-truth bottleneck
    or danger labels. The early-warning experiment below evaluates warnings
    against an explicitly defined congestion-like proxy, not observed
    real-world bottleneck annotations.
    """
)

# ------------------------------------------------------------
# 2. BEHAVIOUR DISTRIBUTION
# ------------------------------------------------------------

st.header("2. Behaviour-state distribution")

dist = distribution.copy()
if selected_sequence != "All recordings":
    dist = dist[dist["sequence_id"] == selected_sequence]

dist_plot = (
    dist.groupby(["sequence_id", "state"])["observations"]
    .sum()
    .reset_index()
)

fig = px.bar(
    dist_plot,
    x="sequence_id",
    y="observations",
    color="state",
    barmode="stack",
    title="Behavioural state composition by recording",
    labels={
        "sequence_id": "Recording",
        "observations": "Observations",
        "state": "Behavioural state"
    }
)
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# 3. SPATIAL BEHAVIOUR MAP
# ------------------------------------------------------------

st.header("3. Spatial behavioural distribution")

spatial = data.copy()
spatial_summary = (
    spatial.groupby(["grid_x", "grid_y", "cell_x_center", "cell_y_center"])
    .agg(
        total_observations=("state_code", "size"),
        slower_observations=("state_code", "sum")
    )
    .reset_index()
)

spatial_summary["slower_state_fraction"] = (
    spatial_summary["slower_observations"] /
    spatial_summary["total_observations"]
)

fig = px.scatter(
    spatial_summary,
    x="cell_x_center",
    y="cell_y_center",
    color="slower_state_fraction",
    size="total_observations",
    hover_data=[
        "grid_x",
        "grid_y",
        "total_observations",
        "slower_state_fraction"
    ],
    color_continuous_scale="RdYlBu_r",
    range_color=[0, 1],
    title="Spatial prevalence of slower, less-aligned behaviour",
    labels={
        "cell_x_center": "X position (m)",
        "cell_y_center": "Y position (m)",
        "slower_state_fraction": "Slower-state fraction",
        "total_observations": "Observation count"
    }
)
fig.update_yaxes(scaleanchor="x", scaleratio=1)
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Each point represents a 1 m × 1 m spatial cell. Colour indicates the "
    "fraction of observations assigned to the slower, less-aligned state. "
    "Point size indicates support."
)


# ------------------------------------------------------------
# 4. TEMPORAL EVOLUTION
# ------------------------------------------------------------

st.header("4. Temporal evolution of behaviour")

temporal = data.copy()
temporal["time_window_seconds"] = (
    temporal["frame"] // 300
) * 10

temporal_summary = (
    temporal.groupby(
        ["sequence_id", "time_window_seconds"]
    )
    .agg(
        total=("state_code", "size"),
        slower_count=("state_code", "sum")
    )
    .reset_index()
)

temporal_summary["slower_state_fraction"] = (
    temporal_summary["slower_count"] /
    temporal_summary["total"]
)

fig = px.line(
    temporal_summary,
    x="time_window_seconds",
    y="slower_state_fraction",
    color="sequence_id",
    markers=True,
    title="Temporal evolution of slower, less-aligned behaviour",
    labels={
        "time_window_seconds": "Elapsed time (seconds)",
        "slower_state_fraction": "Slower-state fraction",
        "sequence_id": "Recording"
    }
)

fig.update_yaxes(range=[0, 1])
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Each line represents a separate recording. The recording is divided "
    "into consecutive 10-second windows. This describes behavioural "
    "composition, not independently validated bottleneck onset."
)


# ------------------------------------------------------------
# 5. TRANSITION MATRIX
# ------------------------------------------------------------

st.header("5. Behavioural state transitions")

transition_labels = [
    "Faster, more-aligned",
    "Slower, less-aligned"
]

transition_plot = go.Figure(
    data=go.Heatmap(
        z=transitions.values,
        x=transition_labels,
        y=transition_labels,
        zmin=0,
        zmax=1,
        text=np.round(transitions.values, 4),
        texttemplate="%{text}",
        colorscale="Blues",
        colorbar=dict(title="Probability")
    )
)
transition_plot.update_layout(
    title="One-frame behavioural state transition probabilities",
    xaxis_title="Next state",
    yaxis_title="Current state"
)
st.plotly_chart(transition_plot, use_container_width=True)

# ------------------------------------------------------------
# 6. FORECASTING PERFORMANCE
# ------------------------------------------------------------

st.header("6. Temporal forecasting performance")

metric = st.selectbox(
    "Select evaluation metric",
    ["balanced_accuracy", "macro_f1", "accuracy"]
)

metric_labels = {
    "balanced_accuracy": "Balanced accuracy",
    "macro_f1": "Macro F1",
    "accuracy": "Accuracy"
}

fig = px.line(
    aggregate,
    x="horizon_seconds",
    y=metric,
    color="model",
    markers=True,
    title=f"{metric_labels[metric]} across prediction horizons",
    labels={
        "horizon_seconds": "Forecast horizon (seconds)",
        metric: metric_labels[metric],
        "model": "Model"
    }
)
fig.update_yaxes(range=[0, 1])
st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    aggregate.round(4),
    use_container_width=True,
    hide_index=True
)

# ------------------------------------------------------------
# 7. RECORDING-WISE FORECASTING EVALUATION
# ------------------------------------------------------------

st.header("7. Per-recording model evaluation")

seq_results = per_sequence.copy()
if selected_sequence != "All recordings":
    seq_results = seq_results[
        seq_results["sequence_id"] == selected_sequence
    ]

chosen_horizon = st.selectbox(
    "Select forecasting horizon",
    sorted(seq_results["horizon_frames"].unique()),
    format_func=lambda x: f"{x} frames ({x / 30:.3f} seconds)"
)

horizon_results = seq_results[
    seq_results["horizon_frames"] == chosen_horizon
]

fig = px.bar(
    horizon_results,
    x="sequence_id",
    y="balanced_accuracy",
    color="model",
    barmode="group",
    title="Balanced accuracy by recording",
    labels={
        "sequence_id": "Recording",
        "balanced_accuracy": "Balanced accuracy",
        "model": "Model"
    }
)
fig.update_yaxes(range=[0, 1])
st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    horizon_results.round(4),
    use_container_width=True,
    hide_index=True
)

# ------------------------------------------------------------
# 8. LOSO CROSS-SEQUENCE EARLY-WARNING EVALUATION
# ------------------------------------------------------------

st.header("8. Cross-sequence early-warning evaluation (LOSO)")

if loso_summary is None:
    st.info(
        "LOSO results are not available yet. Place loso_fold_summary.csv "
        "inside results/loso_instability_transfer."
    )
else:
    loso_view = loso_summary.copy()

    if selected_sequence != "All recordings":
        loso_view = loso_view[
            loso_view["heldout_sequence"] == selected_sequence
        ]

    # Derive pooled metrics from event/warning counts, not an unweighted
    # average of the per-sequence percentages.
    total_events = int(loso_view["proxy_event_count"].sum())
    total_detected = int(loso_view["events_with_warning"].sum())
    total_eligible_alerts = int(
        loso_view["eligible_warning_episodes"].sum()
    )
    total_matched_alerts = int(
        loso_view["matched_warning_episodes"].sum()
    )
    total_unmatched_alerts = int(
        loso_view["unmatched_warning_episodes"].sum()
    )

    pooled_detection = (
        total_detected / total_events if total_events else np.nan
    )
    pooled_precision = (
        total_matched_alerts / total_eligible_alerts
        if total_eligible_alerts else np.nan
    )
    pooled_unmatched = (
        total_unmatched_alerts / total_eligible_alerts
        if total_eligible_alerts else np.nan
    )

    # Per-event lead times are available in the event-level file. If it is
    # absent, use the count-weighted fold means and leave pooled median blank.
    pooled_mean_lead = np.nan
    pooled_median_lead = np.nan
    if loso_events is not None and "lead_time_seconds" in loso_events.columns:
        matched = loso_events[
            loso_events["lead_time_seconds"].notna()
        ]["lead_time_seconds"]
        if len(matched):
            pooled_mean_lead = matched.mean()
            pooled_median_lead = matched.median()
    elif total_detected:
        pooled_mean_lead = (
            (loso_view["mean_lead_time_seconds"].fillna(0) *
             loso_view["events_with_warning"]).sum() / total_detected
        )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Proxy-defined episodes", f"{total_events:,}")
    m2.metric(
        "Event warning detection",
        f"{pooled_detection:.1%}" if pd.notna(pooled_detection) else "—"
    )
    m3.metric(
        "Warning precision*",
        f"{pooled_precision:.1%}" if pd.notna(pooled_precision) else "—"
    )
    m4.metric(
        "Mean lead time",
        f"{pooled_mean_lead:.3f} s" if pd.notna(pooled_mean_lead) else "—"
    )
    m5.metric("Matched / eligible alerts", f"{total_matched_alerts:,} / {total_eligible_alerts:,}")

    st.markdown(
        """
        **Evaluation protocol:** Leave-one-sequence-out (LOSO). In each fold,
        eight recordings calibrate the instability components and determine
        the density, flow and instability thresholds. The remaining recording
        is evaluated as the held-out sequence.

        A proxy episode is defined by regional density at or above the
        training-set 75th percentile, regional mean flow speed at or below
        the training-set 25th percentile, and a minimum duration of 15 frames.
        An eligible warning is an instability-threshold episode in the same
        grid cell within the preceding 30 frames. Warnings and proxy episodes
        are matched chronologically one-to-one: each warning and each event
        can be used at most once.
        """
    )

    st.warning(
        "These are proxy-defined congestion-like episodes, not ground-truth "
        "bottlenecks. The reported warning precision is the fraction of "
        "eligible warning episodes matched to a proxy event under the "
        "one-to-one matching rule; it is not conventional classifier "
        "precision on independently labelled time windows."
    )

    if total_eligible_alerts:
        st.caption(
            f"Unmatched eligible warnings: {total_unmatched_alerts:,} "
            f"({pooled_unmatched:.1%})."
        )

    # Fold-wise performance
    fold_metrics = loso_view.melt(
        id_vars="heldout_sequence",
        value_vars=[
            "event_warning_detection_rate",
            "warning_precision"
        ],
        var_name="metric",
        value_name="score"
    )
    fold_metrics["metric"] = fold_metrics["metric"].map({
        "event_warning_detection_rate": "Event warning detection rate",
        "warning_precision": "Warning precision"
    })

    fig = px.bar(
        fold_metrics,
        x="heldout_sequence",
        y="score",
        color="metric",
        barmode="group",
        title="LOSO early-warning performance by held-out recording",
        labels={
            "heldout_sequence": "Held-out recording",
            "score": "Rate",
            "metric": "Metric"
        },
        hover_data={"score": ":.3f"}
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    # Event counts and alert matching
    count_cols = [
        "proxy_event_count",
        "events_with_warning",
        "eligible_warning_episodes",
        "matched_warning_episodes",
        "unmatched_warning_episodes"
    ]
    count_labels = {
        "proxy_event_count": "Proxy events",
        "events_with_warning": "Events with warning",
        "eligible_warning_episodes": "Eligible warnings",
        "matched_warning_episodes": "Matched warnings",
        "unmatched_warning_episodes": "Unmatched warnings"
    }
    count_plot = loso_view.melt(
        id_vars="heldout_sequence",
        value_vars=count_cols,
        var_name="count_type",
        value_name="episodes"
    )
    count_plot["count_type"] = count_plot["count_type"].map(count_labels)

    fig = px.bar(
        count_plot,
        x="heldout_sequence",
        y="episodes",
        color="count_type",
        barmode="group",
        title="Proxy events and warning-episode matching counts",
        labels={
            "heldout_sequence": "Held-out recording",
            "episodes": "Episode count",
            "count_type": "Count type"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("LOSO fold-level results")
    display_cols = [
        "heldout_sequence",
        "training_sequence_count",
        "training_observations",
        "heldout_test_observations",
        "density_threshold",
        "flow_threshold",
        "instability_threshold",
        "proxy_event_count",
        "events_with_warning",
        "event_warning_detection_rate",
        "mean_lead_time_seconds",
        "median_lead_time_seconds",
        "eligible_warning_episodes",
        "matched_warning_episodes",
        "unmatched_warning_episodes",
        "warning_precision",
        "unmatched_warning_fraction"
    ]
    display_cols = [c for c in display_cols if c in loso_view.columns]
    st.dataframe(
        loso_view[display_cols].round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Important threshold detail: the density threshold is 2.0 in every "
        "fold because regional density is integer-valued and the training "
        "75th-percentile calculation is affected by ties. Therefore, the "
        "density condition (density ≥ 2) is permissive and should be "
        "considered when interpreting the proxy-event counts."
    )

    # Calibration diagnostics
    if calibration is not None:
        st.subheader("Held-out component calibration diagnostics")
        st.markdown(
            "The five instability components are calibrated using the eight "
            "training recordings in each fold. The values below show the "
            "mean percentile assigned to each component in the held-out "
            "recording. Values far from 0.5 indicate a distribution shift "
            "relative to the training calibration distribution."
        )

        calibration_view = calibration.copy()
        if selected_sequence != "All recordings":
            calibration_view = calibration_view[
                calibration_view["heldout_sequence"] == selected_sequence
            ]

        fig = px.bar(
            calibration_view,
            x="heldout_sequence",
            y="heldout_mean_percentile",
            color="component",
            barmode="group",
            title="Mean calibrated percentile of held-out components",
            labels={
                "heldout_sequence": "Held-out recording",
                "heldout_mean_percentile": "Mean percentile",
                "component": "Instability component"
            }
        )
        fig.add_hline(
            y=0.5,
            line_dash="dash",
            line_color="gray",
            annotation_text="Training-distribution midpoint"
        )
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            calibration_view.round(4),
            use_container_width=True,
            hide_index=True
        )

    
# Event-level and warning-level inspection

if loso_events is not None:
    st.subheader("Held-out proxy-event records")

    event_view = loso_events.copy()

    if selected_sequence != "All recordings":
        event_view = event_view[
            event_view["sequence_id"] == selected_sequence
        ]

    st.caption(
        f"Showing up to 500 of {len(event_view):,} proxy events"
    )

    st.dataframe(
        event_view.head(500),
        use_container_width=True,
        hide_index=True
    )

if loso_warnings is not None:
    st.subheader("Held-out warning episodes")

    warning_view = loso_warnings.copy()

    if selected_sequence != "All recordings":
        warning_view = warning_view[
            warning_view["sequence_id"] == selected_sequence
        ]

    st.caption(
        f"Showing up to 500 of {len(warning_view):,} warning episodes"
    )

    st.dataframe(
        warning_view.head(500),
        use_container_width=True,
        hide_index=True
    )

# ------------------------------------------------------------
# 9. DOWNLOADS
# ------------------------------------------------------------

st.header("9. Research result files")

download_files = [
    (BASE, "forecasting_aggregate_results.csv", "Aggregate forecasting results"),
    (BASE, "forecasting_per_sequence_results.csv", "Per-recording forecasting results"),
    (BASE, "behaviour_state_distribution.csv", "Behaviour-state distribution"),
    (BASE, "transition_probabilities.csv", "Transition probabilities"),
    (BASE, "FINAL_EXPERIMENT_REPORT.txt", "Final experiment report"),
    (LOSO_BASE, "loso_fold_summary.csv", "LOSO fold summary"),
    (LOSO_BASE, "loso_component_calibration_diagnostics.csv", "LOSO calibration diagnostics"),
    (LOSO_BASE, "loso_heldout_events.csv", "LOSO held-out events"),
    (LOSO_BASE, "loso_heldout_warning_episodes.csv", "LOSO held-out warning episodes")
]

for folder, filename, label in download_files:
    path = os.path.join(folder, filename)
    if os.path.exists(path):
        with open(path, "rb") as f:
            st.download_button(
                label=f"Download {label}",
                data=f.read(),
                file_name=filename,
                key=f"download_{filename}"
            )

st.divider()
st.caption(
    "Research prototype | MADRAS trajectory dataset | Unsupervised "
    "behaviour discovery, temporal forecasting and cross-sequence "
    "proxy-based early-warning evaluation"
)
