from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\CV")

INPUT = (
    ROOT / "results" / "research_extensions"
    / "instability_index.csv"
)

OUT = ROOT / "results" / "loso_instability_transfer"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_SAMPLES_PER_SEQUENCE = 20000

DENSITY_Q = 0.75
FLOW_Q = 0.25
INSTABILITY_Q = 0.75

MIN_EVENT_FRAMES = 15
WARNING_WINDOW = 30       # 30 frames = 1 second at 30 FPS

# Positive components increase instability.
# Negative components are inverted during calibration.
COMPONENTS = {
    "speed_std": 1,
    "mean_local_speed_variation": 1,
    "regional_direction_disagreement": 1,
    "mean_local_flow_coherence": -1,
    "mean_focal_alignment": -1,
}

REQUIRED = [
    "sequence_id", "frame", "grid_x", "grid_y",
    "split", "regional_density", "regional_mean_flow_speed",
    *COMPONENTS.keys()
]


# ============================================================
# HELPERS
# ============================================================

def equal_sequence_samples(df, column, sequence_ids):
    """
    Take an equally sized deterministic sample from each
    training sequence to prevent large recordings dominating
    the calibration distribution.
    """
    samples = []

    for sequence_id in sequence_ids:

        values = (
            df.loc[df["sequence_id"] == sequence_id, column]
            .dropna()
            .to_numpy(dtype=float)
        )

        if len(values) == 0:
            continue

        if len(values) > MAX_SAMPLES_PER_SEQUENCE:
            indices = np.linspace(
                0, len(values) - 1,
                MAX_SAMPLES_PER_SEQUENCE,
                dtype=int
            )
            values = values[indices]

        samples.append(values)

    if not samples:
        raise ValueError(
            f"No training samples available for {column}"
        )

    return np.concatenate(samples)


def empirical_percentile(values, reference):
    """
    Map values to [0,1] using the empirical training CDF.
    Held-out observations never influence reference.
    """
    reference = np.sort(
        np.asarray(reference, dtype=float)
    )

    values = np.asarray(values, dtype=float)

    return np.searchsorted(
        reference, values, side="right"
    ) / len(reference)


def find_runs(group, condition_column, minimum_length=1):
    """
    Find consecutive positive-frame runs within one grid cell.
    Missing frames break a run.
    """
    group = group.sort_values("frame").copy()

    frames = group["frame"].to_numpy()
    condition = group[condition_column].to_numpy(dtype=bool)

    runs = []
    start = None
    previous_frame = None

    for frame, positive in zip(frames, condition):

        consecutive = (
            previous_frame is not None
            and frame == previous_frame + 1
        )

        if positive:

            if start is None or not consecutive:
                if start is not None:
                    end = previous_frame
                    if end - start + 1 >= minimum_length:
                        runs.append((int(start), int(end)))

                start = int(frame)

        else:

            if start is not None:
                end = previous_frame
                if end - start + 1 >= minimum_length:
                    runs.append((int(start), int(end)))

                start = None

        previous_frame = int(frame)

    if start is not None:
        end = previous_frame
        if end - start + 1 >= minimum_length:
            runs.append((int(start), int(end)))

    return runs


def detect_events_and_alerts(test_df, density_threshold,
                             flow_threshold, index_threshold):

    event_records = []
    alert_records = []

    group_columns = ["grid_x", "grid_y"]

    for (grid_x, grid_y), group in test_df.groupby(
        group_columns, sort=False
    ):

        group = group.sort_values("frame").copy()

        group["proxy_positive"] = (
            (group["regional_density"] >= density_threshold)
            & (
                group["regional_mean_flow_speed"]
                <= flow_threshold
            )
        )

        group["warning_positive"] = (
            group["instability_index"] >= index_threshold
        )

        # ----------------------------------------------------
        # Proxy-defined congestion-like episodes
        # ----------------------------------------------------

        for start, end in find_runs(
            group, "proxy_positive", MIN_EVENT_FRAMES
        ):

            event_records.append({
                "grid_x": int(grid_x),
                "grid_y": int(grid_y),
                "event_start_frame": start,
                "event_end_frame": end,
                "duration_frames": end - start + 1,
                "duration_seconds": (end - start + 1) / 30.0,
            })

        # ----------------------------------------------------
        # Instability warning episodes
        # ----------------------------------------------------

        for start, end in find_runs(
            group, "warning_positive", 1
        ):

            alert_records.append({
                "grid_x": int(grid_x),
                "grid_y": int(grid_y),
                "warning_start_frame": start,
                "warning_end_frame": end,
                "warning_duration_frames": end - start + 1,
            })

    events = pd.DataFrame(event_records)
    alerts = pd.DataFrame(alert_records)

    if events.empty:
        events = pd.DataFrame(columns=[
            "grid_x", "grid_y", "event_start_frame",
            "event_end_frame", "duration_frames",
            "duration_seconds"
        ])

    if alerts.empty:
        alerts = pd.DataFrame(columns=[
            "grid_x", "grid_y", "warning_start_frame",
            "warning_end_frame", "warning_duration_frames"
        ])

    # --------------------------------------------------------
    # One-to-one event-warning matching
    # --------------------------------------------------------

    alerts = alerts.reset_index(drop=True).copy()
    alerts["warning_id"] = np.arange(len(alerts), dtype=int)

    # Warnings beginning during an existing event are ineligible.
    eligible_alert_ids = set()

    for _, alert in alerts.iterrows():

        same_cell_events = events[
            (events["grid_x"] == alert["grid_x"])
            & (events["grid_y"] == alert["grid_y"])
        ]

        starts_during_event = (
            (
                same_cell_events["event_start_frame"]
                <= alert["warning_start_frame"]
            )
            & (
                same_cell_events["event_end_frame"]
                >= alert["warning_start_frame"]
            )
        ).any()

        if not starts_during_event:
            eligible_alert_ids.add(int(alert["warning_id"]))

    used_warning_ids = set()
    matched_event_records = []

    ordered_events = events.sort_values(
        ["event_start_frame", "grid_y", "grid_x"]
    )

    for _, event in ordered_events.iterrows():

        candidates = alerts[
            (alerts["grid_x"] == event["grid_x"])
            & (alerts["grid_y"] == event["grid_y"])
            & (
                alerts["warning_start_frame"]
                < event["event_start_frame"]
            )
            & (
                alerts["warning_start_frame"]
                >= event["event_start_frame"] - WARNING_WINDOW
            )
            & alerts["warning_id"].isin(eligible_alert_ids)
            & ~alerts["warning_id"].isin(used_warning_ids)
        ]

        if not candidates.empty:

            selected = candidates.sort_values(
                "warning_start_frame",
                ascending=False
            ).iloc[0]

            warning_id = int(selected["warning_id"])
            used_warning_ids.add(warning_id)

            warning_frame = int(selected["warning_start_frame"])
            lead_frames = int(
                event["event_start_frame"] - warning_frame
            )
            warning_detected = True

        else:
            warning_id = np.nan
            warning_frame = np.nan
            lead_frames = np.nan
            warning_detected = False

        matched_event_records.append({
            **event.to_dict(),
            "warning_detected": warning_detected,
            "matched_warning_id": warning_id,
            "first_warning_frame": warning_frame,
            "lead_time_frames": lead_frames,
            "lead_time_seconds": (
                lead_frames / 30.0
                if pd.notna(lead_frames) else np.nan
            )
        })

    matched_events = pd.DataFrame(matched_event_records)

    eligible_alert_count = len(eligible_alert_ids)
    matched_warning_count = len(used_warning_ids)
    false_alert_count = eligible_alert_count - matched_warning_count

    alerts["eligible_warning"] = alerts["warning_id"].isin(
        eligible_alert_ids
    )
    alerts["matched_to_event"] = alerts["warning_id"].isin(
        used_warning_ids
    )

    return (
        matched_events,
        alerts,
        eligible_alert_count,
        false_alert_count
    )


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

print("=" * 78)
print("LOSO CROSS-SEQUENCE INSTABILITY TRANSFER")
print("=" * 78)

df = pd.read_csv(INPUT)

missing = sorted(set(REQUIRED) - set(df.columns))

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.dropna(subset=REQUIRED).copy()

sequences = sorted(df["sequence_id"].unique())

print("Total observations:", len(df))
print("Sequences:", len(sequences))
print("Calibration samples per sequence:", MAX_SAMPLES_PER_SEQUENCE)

fold_summaries = []
all_event_results = []
all_alert_results = []
all_calibration_results = []


# ============================================================
# NINE LOSO FOLDS
# ============================================================

for fold_number, heldout_sequence in enumerate(sequences, start=1):

    print("\n" + "-" * 78)
    print(
        f"FOLD {fold_number}/{len(sequences)}"
        f" | HELD OUT: {heldout_sequence}"
    )
    print("-" * 78)

    training_sequences = [
        sequence for sequence in sequences
        if sequence != heldout_sequence
    ]

    # Use chronological training portions of the eight
    # calibration sequences only.
    training_data = df[
        df["sequence_id"].isin(training_sequences)
        & (df["split"] == "train")
    ].copy()

    # Evaluate on the held-out recording's chronological
    # test portion only.
    test_data = df[
        (df["sequence_id"] == heldout_sequence)
        & (df["split"] == "test")
    ].copy()

    if training_data.empty or test_data.empty:
        raise ValueError(
            f"Empty train/test data in fold {heldout_sequence}"
        )

    print("Training observations:", len(training_data))
    print("Held-out test observations:", len(test_data))

    # --------------------------------------------------------
    # 1. Fit component calibration using eight sequences
    # --------------------------------------------------------

    calibrated_components = []

    for component, direction in COMPONENTS.items():

        reference = equal_sequence_samples(
            training_data,
            component,
            training_sequences
        )

        raw_values = test_data[component].to_numpy(dtype=float)

        percentile = empirical_percentile(
            raw_values, reference
        )

        if direction < 0:
            percentile = 1.0 - percentile

        calibrated_components.append(percentile)

        all_calibration_results.append({
            "heldout_sequence": heldout_sequence,
            "component": component,
            "training_sequences": len(training_sequences),
            "calibration_samples": len(reference),
            "heldout_mean_percentile": float(
                np.mean(percentile)
            )
        })

    test_data["instability_index"] = np.mean(
        np.vstack(calibrated_components),
        axis=0
    )

    # --------------------------------------------------------
    # 2. Learn thresholds from eight training sequences
    # --------------------------------------------------------

    density_reference = equal_sequence_samples(
        training_data,
        "regional_density",
        training_sequences
    )

    flow_reference = equal_sequence_samples(
        training_data,
        "regional_mean_flow_speed",
        training_sequences
    )

    # Build training instability reference using the same
    # component calibration procedure.
    training_index_components = []

    for component, direction in COMPONENTS.items():

        reference = equal_sequence_samples(
            training_data,
            component,
            training_sequences
        )

        values = training_data[component].to_numpy(dtype=float)

        percentile = empirical_percentile(values, reference)

        if direction < 0:
            percentile = 1.0 - percentile

        training_index_components.append(percentile)

    training_instability_index = np.mean(
        np.vstack(training_index_components),
        axis=0
    )

    density_threshold = float(
        np.quantile(density_reference, DENSITY_Q)
    )

    flow_threshold = float(
        np.quantile(flow_reference, FLOW_Q)
    )

    index_threshold = float(
        np.quantile(
            training_instability_index,
            INSTABILITY_Q
        )
    )

    print("Density threshold:", round(density_threshold, 4))
    print("Flow threshold:", round(flow_threshold, 4))
    print("Instability threshold:", round(index_threshold, 4))

    # --------------------------------------------------------
    # 3. Detect held-out events and warning episodes
    # --------------------------------------------------------

    (
        events,
        alerts,
        eligible_alerts,
        false_alerts
    ) = detect_events_and_alerts(
        test_data,
        density_threshold,
        flow_threshold,
        index_threshold
    )

    if not events.empty:
        events.insert(0, "sequence_id", heldout_sequence)

    if not alerts.empty:
        alerts.insert(0, "sequence_id", heldout_sequence)

    all_event_results.append(events)
    all_alert_results.append(alerts)

    event_count = len(events)

    detected_count = (
        int(events["warning_detected"].sum())
        if event_count else 0
    )

    detection_rate = (
        detected_count / event_count
        if event_count else np.nan
    )

    lead_times = (
        events.loc[
            events["warning_detected"],
            "lead_time_seconds"
        ].dropna()
        if event_count else pd.Series(dtype=float)
    )

    mean_lead = (
        float(lead_times.mean())
        if len(lead_times) else np.nan
    )

    median_lead = (
        float(lead_times.median())
        if len(lead_times) else np.nan
    )

    false_alert_rate = (
        false_alerts / eligible_alerts
        if eligible_alerts else np.nan
    )

    matched_warning_count = eligible_alerts - false_alerts

    warning_precision = (
        matched_warning_count / eligible_alerts
        if eligible_alerts else np.nan
    )

    summary = {
        "heldout_sequence": heldout_sequence,
        "training_sequence_count": len(training_sequences),
        "training_observations": len(training_data),
        "heldout_test_observations": len(test_data),
        "density_threshold": density_threshold,
        "flow_threshold": flow_threshold,
        "instability_threshold": index_threshold,
        "proxy_event_count": event_count,
        "events_with_warning": detected_count,
        "event_warning_detection_rate": detection_rate,
        "mean_lead_time_seconds": mean_lead,
        "median_lead_time_seconds": median_lead,
        "eligible_warning_episodes": eligible_alerts,
        "matched_warning_episodes": matched_warning_count,
        "unmatched_warning_episodes": false_alerts,
        "warning_precision": warning_precision,
        "unmatched_warning_fraction": false_alert_rate,
    }

    fold_summaries.append(summary)

    print("Proxy-defined episodes:", event_count)
    print("Episodes with prior warning:", detected_count)
    print("Event warning detection rate:", detection_rate)
    print("Mean warning lead time:", mean_lead)
    print("Eligible warning episodes:", eligible_alerts)
    print("Matched warning episodes:", matched_warning_count)
    print("Unmatched warning episodes:", false_alerts)
    print("Warning precision:", warning_precision)


# ============================================================
# SAVE RESULTS
# ============================================================

summary_df = pd.DataFrame(fold_summaries)

events_df = (
    pd.concat(all_event_results, ignore_index=True)
    if all_event_results else pd.DataFrame()
)

alerts_df = (
    pd.concat(all_alert_results, ignore_index=True)
    if all_alert_results else pd.DataFrame()
)

calibration_df = pd.DataFrame(all_calibration_results)

summary_df.to_csv(
    OUT / "loso_fold_summary.csv", index=False
)

events_df.to_csv(
    OUT / "loso_heldout_events.csv", index=False
)

alerts_df.to_csv(
    OUT / "loso_heldout_warning_episodes.csv", index=False
)

calibration_df.to_csv(
    OUT / "loso_component_calibration_diagnostics.csv",
    index=False
)

print("\n" + "=" * 78)
print("FINAL LOSO SUMMARY")
print("=" * 78)

print(summary_df.round(4).to_string(index=False))

valid_events = summary_df["proxy_event_count"].sum()
total_detected = summary_df["events_with_warning"].sum()

pooled_detection_rate = (
    total_detected / valid_events
    if valid_events else np.nan
)

total_eligible_alerts = (
    summary_df["eligible_warning_episodes"].sum()
)

total_unmatched_alerts = (
    summary_df["unmatched_warning_episodes"].sum()
)

pooled_unmatched_fraction = (
    total_unmatched_alerts / total_eligible_alerts
    if total_eligible_alerts else np.nan
)

print("\nPOOLED EVENT WARNING DETECTION RATE:",
      round(pooled_detection_rate, 4)
      if pd.notna(pooled_detection_rate) else "N/A")

print("POOLED UNMATCHED WARNING FRACTION:",
      round(pooled_unmatched_fraction, 4)
      if pd.notna(pooled_unmatched_fraction) else "N/A")

print("\nSaved outputs to:", OUT)
print("LOSO experiment completed.")
