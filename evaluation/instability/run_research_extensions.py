import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ==========================================================
# CONFIGURATION
# ==========================================================

INPUT = r"results/final_integrated_analysis/all_behaviour_states.csv"
OUT = r"results/research_extensions"

os.makedirs(OUT, exist_ok=True)

HORIZONS = [1, 5, 15, 30]
MIN_EVENT_DURATION = 15
WARNING_WINDOW = 30

# ==========================================================
# LOAD DATA
# ==========================================================

print("\n[1/5] Loading state-labelled observations...")

df = pd.read_csv(INPUT)

required = [
    "sequence_id", "frame", "grid_x", "grid_y",
    "state_code", "split",
    "mean_speed", "speed_std",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment",
    "regional_density",
    "regional_mean_flow_speed",
    "regional_direction_disagreement"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.sort_values(
    ["sequence_id", "grid_x", "grid_y", "frame"]
).reset_index(drop=True)

print("Observations:", len(df))
print("Sequences:", df.sequence_id.nunique())

# ==========================================================
# NOVELTY 1: MULTIDIMENSIONAL INSTABILITY INDEX
# ==========================================================

print("\n[2/5] Computing multidimensional instability index...")

# Higher values indicate potentially more unstable movement.
# Density and regional flow speed are deliberately excluded.
INDICATORS = {
    "speed_std": 1,
    "mean_local_speed_variation": 1,
    "regional_direction_disagreement": 1,
    "mean_local_flow_coherence": -1,
    "mean_focal_alignment": -1
}

# Leakage-safe percentile transformation:
# Fit each sequence's empirical distribution on TRAIN data only.
# Apply that same distribution to both train and test observations.

for feature, direction in INDICATORS.items():

    output_column = f"index_{feature}"
    df[output_column] = np.nan

    for sequence, indices in df.groupby("sequence_id").groups.items():

        sequence_data = df.loc[indices]

        train_values = sequence_data.loc[
            sequence_data["split"] == "train", feature
        ].dropna().to_numpy()

        if len(train_values) == 0:
            raise ValueError(
                f"No training observations for {sequence}, feature {feature}"
            )

        sorted_train = np.sort(train_values)

        values = sequence_data[feature].to_numpy()
        valid = pd.notna(values)

        ranks = np.full(len(values), np.nan)

        ranks[valid] = (
            np.searchsorted(
                sorted_train,
                values[valid],
                side="right"
            ) / len(sorted_train)
        )

        if direction == -1:
            ranks[valid] = 1 - ranks[valid]

        df.loc[indices, output_column] = ranks

index_columns = [f"index_{c}" for c in INDICATORS]

df["instability_index"] = df[index_columns].mean(axis=1)

# This is a transparent equal-weight index, not a learned probability.
df["instability_level"] = pd.cut(
    df["instability_index"],
    bins=[-0.001, 0.25, 0.50, 0.75, 1.001],
    labels=["Low", "Moderate", "Elevated", "High"]
)

df.to_csv(
    os.path.join(OUT, "instability_index.csv"),
    index=False
)

index_summary = (
    df.groupby(["sequence_id", "split"], observed=True)
      .agg(
          observations=("instability_index", "size"),
          mean_index=("instability_index", "mean"),
          median_index=("instability_index", "median"),
          high_index_fraction=(
              "instability_level",
              lambda x: (x == "High").mean()
          )
      )
      .reset_index()
)

index_summary.to_csv(
    os.path.join(OUT, "instability_index_summary.csv"),
    index=False
)

print(index_summary.round(4).to_string(index=False))

# ==========================================================
# NOVELTY 2: SPATIAL PROPAGATION
# ==========================================================

print("\n[3/5] Measuring neighbouring-cell state propagation...")

# A source cell is compared with its four immediate
# Manhattan neighbours at future frames.
#
# Only actually observed collective cells are compared.
# Missing cell-frame records are not assumed to be state 0.

base = df[
    ["sequence_id", "frame", "grid_x", "grid_y", "state_code"]
].copy()

propagation_results = []

directions = [
    (1, 0), (-1, 0), (0, 1), (0, -1)
]

for horizon in HORIZONS:

    target = base.copy()
    target["frame"] = target["frame"] - horizon

    target = target.rename(
        columns={
            "grid_x": "target_x",
            "grid_y": "target_y",
            "state_code": "target_state"
        }
    )

    lag_values = []

    for dx, dy in directions:

        source = base.copy()
        source["target_x"] = source["grid_x"] + dx
        source["target_y"] = source["grid_y"] + dy

        joined = source.merge(
            target,
            on=[
                "sequence_id", "frame",
                "target_x", "target_y"
            ],
            how="inner"
        )

        if len(joined) == 0:
            continue

        joined["lag"] = horizon
        joined["direction_x"] = dx
        joined["direction_y"] = dy

        lag_values.append(joined)

    if not lag_values:
        continue

    pairs = pd.concat(lag_values, ignore_index=True)

    for source_state in [0, 1]:

        subset = pairs[
            pairs["state_code"] == source_state
        ]

        if len(subset) == 0:
            continue

        conditional_probability = (
            subset["target_state"] == 1
        ).mean()

        baseline_probability = (
            pairs["target_state"] == 1
        ).mean()

        propagation_results.append({
            "horizon_frames": horizon,
            "horizon_seconds": horizon / 30,
            "source_state": source_state,
            "source_state_name": (
                "faster_more_aligned"
                if source_state == 0
                else "slower_less_aligned"
            ),
            "neighbour_slower_state_probability":
                conditional_probability,
            "overall_neighbour_slower_probability":
                baseline_probability,
            "probability_difference":
                conditional_probability - baseline_probability,
            "probability_lift": (
                conditional_probability / baseline_probability
                if baseline_probability > 0 else np.nan
            ),
            "paired_observations": len(subset)
        })

propagation = pd.DataFrame(propagation_results)

propagation.to_csv(
    os.path.join(OUT, "spatial_propagation_results.csv"),
    index=False
)

print(propagation.round(4).to_string(index=False))

# ==========================================================
# NOVELTY 3: PROXY CONGESTION AND LEAD TIME
# ==========================================================

print("\n[4/5] Detecting proxy congestion episodes and warning lead time...")

events = []
warning_results = []

for seq, group in df.groupby("sequence_id"):

    train = group[group["split"] == "train"]
    test = group[group["split"] == "test"].copy()

    if len(train) == 0 or len(test) == 0:
        continue

    # Thresholds learned from training data only.
    density_threshold = train["regional_density"].quantile(0.75)
    flow_threshold = train["regional_mean_flow_speed"].quantile(0.25)
    index_threshold = train["instability_index"].quantile(0.75)

    test["proxy_congestion"] = (
        (test["regional_density"] >= density_threshold) &
        (test["regional_mean_flow_speed"] <= flow_threshold)
    )

    test = test.sort_values(
        ["grid_x", "grid_y", "frame"]
    )

    # Identify consecutive proxy-positive runs within each cell.
    for (gx, gy), cell in test.groupby(["grid_x", "grid_y"]):

        cell = cell.sort_values("frame").copy()

        positive = cell["proxy_congestion"].fillna(False)

        # New run when condition changes or frame continuity breaks.
        frame_gap = cell["frame"].diff().ne(1)

        new_run = (
            positive.ne(positive.shift(fill_value=False)) |
            frame_gap
        )

        cell["_run"] = new_run.cumsum()

        positive_rows = cell[positive]

        for run_id, run in positive_rows.groupby("_run"):

            start = int(run["frame"].min())
            end = int(run["frame"].max())
            duration = end - start + 1

            if duration < MIN_EVENT_DURATION:
                continue

            events.append({
                "sequence_id": seq,
                "grid_x": gx,
                "grid_y": gy,
                "event_start_frame": start,
                "event_end_frame": end,
                "duration_frames": duration,
                "duration_seconds": duration / 30,
                "density_threshold": density_threshold,
                "flow_threshold": flow_threshold
            })

            # Examine the preceding 1-second window.
            previous = cell[
                (cell["frame"] >= start - WARNING_WINDOW) &
                (cell["frame"] < start)
            ].copy()

            warning = previous[
                previous["instability_index"] >= index_threshold
            ]

            if len(warning):
                first_warning_frame = int(warning["frame"].min())
                lead_frames = start - first_warning_frame

                detected = True
            else:
                first_warning_frame = np.nan
                lead_frames = np.nan
                detected = False

            warning_results.append({
                "sequence_id": seq,
                "grid_x": gx,
                "grid_y": gy,
                "event_start_frame": start,
                "event_duration_frames": duration,
                "index_threshold": index_threshold,
                "warning_detected": detected,
                "first_warning_frame": first_warning_frame,
                "lead_time_frames": lead_frames,
                "lead_time_seconds": (
                    lead_frames / 30
                    if detected else np.nan
                )
            })

events_df = pd.DataFrame(events)
warnings_df = pd.DataFrame(warning_results)

events_df.to_csv(
    os.path.join(OUT, "proxy_congestion_episodes.csv"),
    index=False
)

warnings_df.to_csv(
    os.path.join(OUT, "early_warning_lead_time.csv"),
    index=False
)

print("Proxy episodes:", len(events_df))
print("Warning evaluations:", len(warnings_df))

if len(warnings_df):

    print(
        "Warning detection rate:",
        round(warnings_df["warning_detected"].mean(), 4)
    )

    detected = warnings_df[
        warnings_df["warning_detected"]
    ]

    if len(detected):
        print(
            "Mean lead time (seconds):",
            round(detected["lead_time_seconds"].mean(), 4)
        )

        print(
            "Median lead time (seconds):",
            round(detected["lead_time_seconds"].median(), 4)
        )

# ==========================================================
# FINAL REPORT
# ==========================================================

print("\n[5/5] Saving consolidated report...")

report_path = os.path.join(
    OUT, "BATCH1_RESEARCH_REPORT.txt"
)

with open(report_path, "w", encoding="utf-8") as f:

    f.write("MULTIDIMENSIONAL CROWD INSTABILITY ANALYSIS\n")
    f.write("=" * 65 + "\n\n")

    f.write(f"Observations: {len(df)}\n")
    f.write(f"Sequences: {df['sequence_id'].nunique()}\n\n")

    f.write("1. INSTABILITY INDEX\n")
    f.write(index_summary.round(4).to_string(index=False))

    f.write("\n\n2. SPATIAL PROPAGATION\n")
    f.write(propagation.round(4).to_string(index=False))

    f.write("\n\n3. PROXY CONGESTION EPISODES\n")
    f.write(f"Total episodes: {len(events_df)}\n")

    f.write("\n\n4. EARLY WARNING\n")
    f.write(warnings_df.round(4).to_string(index=False))

    f.write(
        "\n\nLIMITATIONS\n"
        "The instability index is an exploratory equal-weight score.\n"
        "Spatial propagation measures temporal association, not causation.\n"
        "Congestion episodes are proxy-defined using training thresholds.\n"
        "Warning lead times do not establish real bottleneck prediction.\n"
        "The dataset contains trajectory recordings, not independently\n"
        "annotated bottleneck-event ground truth.\n"
    )

print("\nBATCH 1 COMPLETE")
print("Output directory:", OUT)
print("Report:", report_path)
