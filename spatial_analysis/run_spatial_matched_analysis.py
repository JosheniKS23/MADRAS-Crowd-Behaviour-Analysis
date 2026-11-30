import os
import numpy as np
import pandas as pd

INPUT = "results/final_integrated_analysis/all_behaviour_states.csv"
OUT = "results/research_extensions"

os.makedirs(OUT, exist_ok=True)

HORIZONS = [1, 5, 15, 30]

df = pd.read_csv(INPUT)

base = df[
    ["sequence_id", "frame", "grid_x", "grid_y", "state_code"]
].copy()

directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

all_results = []
sequence_results = []

for horizon in HORIZONS:

    target = base.copy()

    # Align future target observations with source frame t.
    target["frame"] = target["frame"] - horizon

    target = target.rename(columns={
        "grid_x": "target_x",
        "grid_y": "target_y",
        "state_code": "target_state"
    })

    direction_pairs = []

    for dx, dy in directions:

        source = base.copy()

        source["target_x"] = source["grid_x"] + dx
        source["target_y"] = source["grid_y"] + dy

        joined = source.merge(
            target,
            on=[
                "sequence_id",
                "frame",
                "target_x",
                "target_y"
            ],
            how="inner"
        )

        if len(joined):
            direction_pairs.append(joined)

    if not direction_pairs:
        continue

    pairs = pd.concat(direction_pairs, ignore_index=True)

    # Compare the two source states within the same
    # sequence and source frame.
    matched = (
        pairs.groupby(
            ["sequence_id", "frame", "state_code"]
        )["target_state"]
        .agg(["mean", "count"])
        .reset_index()
    )

    pivot = matched.pivot(
        index=["sequence_id", "frame"],
        columns="state_code",
        values="mean"
    )

    counts = matched.pivot(
        index=["sequence_id", "frame"],
        columns="state_code",
        values="count"
    )

    # Only retain frames containing both source states.
    if 0 not in pivot.columns or 1 not in pivot.columns:
        continue

    valid = pivot.dropna(subset=[0, 1]).copy()

    valid["matched_difference"] = valid[1] - valid[0]

    valid["faster_source_probability"] = valid[0]
    valid["slower_source_probability"] = valid[1]

    valid["faster_pair_count"] = counts.loc[
        valid.index, 0
    ]

    valid["slower_pair_count"] = counts.loc[
        valid.index, 1
    ]

    valid["horizon_frames"] = horizon
    valid["horizon_seconds"] = horizon / 30

    all_results.append(valid.reset_index())

    for sequence, group in valid.reset_index().groupby("sequence_id"):

        sequence_results.append({
            "sequence_id": sequence,
            "horizon_frames": horizon,
            "matched_frames": len(group),
            "mean_faster_source_probability":
                group["faster_source_probability"].mean(),
            "mean_slower_source_probability":
                group["slower_source_probability"].mean(),
            "mean_matched_difference":
                group["matched_difference"].mean(),
            "median_matched_difference":
                group["matched_difference"].median(),
            "fraction_positive_difference":
                (group["matched_difference"] > 0).mean()
        })

if not all_results:
    raise RuntimeError("No matched spatial comparisons were generated.")

matched_all = pd.concat(all_results, ignore_index=True)
sequence_summary = pd.DataFrame(sequence_results)

matched_all.to_csv(
    f"{OUT}/spatial_matched_frame_details.csv",
    index=False
)

sequence_summary.to_csv(
    f"{OUT}/spatial_matched_sequence_summary.csv",
    index=False
)

overall = (
    matched_all.groupby("horizon_frames")
    .agg(
        matched_frames=("matched_difference", "size"),
        mean_difference=("matched_difference", "mean"),
        median_difference=("matched_difference", "median"),
        positive_difference_fraction=(
            "matched_difference",
            lambda x: (x > 0).mean()
        )
    )
    .reset_index()
)

overall["horizon_seconds"] = overall["horizon_frames"] / 30

overall.to_csv(
    f"{OUT}/spatial_matched_overall_summary.csv",
    index=False
)

print("\n========== MATCHED SPATIAL ASSOCIATION ==========")
print(overall.round(4).to_string(index=False))

print("\n========== RESULTS BY SEQUENCE ==========")
print(sequence_summary.round(4).to_string(index=False))

print("\nSaved:")
print("spatial_matched_frame_details.csv")
print("spatial_matched_sequence_summary.csv")
print("spatial_matched_overall_summary.csv")
