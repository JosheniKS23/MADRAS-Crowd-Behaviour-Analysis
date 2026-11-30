import os
import numpy as np
import pandas as pd

INPUT = "results/final_integrated_analysis/all_behaviour_states.csv"
OUT = "results/research_extensions"

os.makedirs(OUT, exist_ok=True)

HORIZONS = [1, 5, 15, 30]
BLOCK_SIZE = 2

df = pd.read_csv(INPUT)

base = df[
    ["sequence_id", "frame", "grid_x", "grid_y", "state_code"]
].copy()

# Every source cell/frame should have only one state.
duplicates = base.duplicated(
    ["sequence_id", "frame", "grid_x", "grid_y"]
).sum()

if duplicates:
    raise ValueError(
        f"Found {duplicates} duplicate source cell-frame records."
    )

base["region_x"] = base["grid_x"] // BLOCK_SIZE
base["region_y"] = base["grid_y"] // BLOCK_SIZE

directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

all_details = []
sequence_results = []

for horizon in HORIZONS:

    target = base[
        ["sequence_id", "frame", "grid_x", "grid_y", "state_code"]
    ].copy()

    # Align future target observations with source time t.
    target["frame"] = target["frame"] - horizon

    target = target.rename(columns={
        "grid_x": "target_x",
        "grid_y": "target_y",
        "state_code": "target_state"
    })

    neighbour_parts = []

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
            neighbour_parts.append(joined)

    if not neighbour_parts:
        continue

    pairs = pd.concat(neighbour_parts, ignore_index=True)

    # One outcome per source cell and frame:
    # average future state among its observed neighbours.
    cell_outcomes = (
        pairs.groupby(
            [
                "sequence_id", "frame",
                "grid_x", "grid_y",
                "region_x", "region_y",
                "state_code"
            ],
            as_index=False
        )
        .agg(
            neighbour_slower_fraction=("target_state", "mean"),
            observed_neighbours=("target_state", "size")
        )
    )

    # Equal-weight source cells within each spatial block,
    # sequence, frame and source state.
    block_outcomes = (
        cell_outcomes.groupby(
            [
                "sequence_id", "frame",
                "region_x", "region_y",
                "state_code"
            ],
            as_index=False
        )
        .agg(
            mean_neighbour_slower_fraction=(
                "neighbour_slower_fraction", "mean"
            ),
            source_cells=("grid_x", "size")
        )
    )

    values = block_outcomes.pivot(
        index=[
            "sequence_id", "frame",
            "region_x", "region_y"
        ],
        columns="state_code",
        values="mean_neighbour_slower_fraction"
    )

    counts = block_outcomes.pivot(
        index=[
            "sequence_id", "frame",
            "region_x", "region_y"
        ],
        columns="state_code",
        values="source_cells"
    )

    if 0 not in values.columns or 1 not in values.columns:
        continue

    matched = values.dropna(subset=[0, 1]).copy()

    matched["matched_difference"] = matched[1] - matched[0]
    matched["faster_source_probability"] = matched[0]
    matched["slower_source_probability"] = matched[1]

    matched["faster_source_cells"] = counts.loc[matched.index, 0]
    matched["slower_source_cells"] = counts.loc[matched.index, 1]

    matched = matched.reset_index()

    matched["horizon_frames"] = horizon
    matched["horizon_seconds"] = horizon / 30

    all_details.append(matched)

    for sequence, group in matched.groupby("sequence_id"):

        sequence_results.append({
            "sequence_id": sequence,
            "horizon_frames": horizon,
            "matched_region_frames": len(group),
            "mean_difference": group["matched_difference"].mean(),
            "median_difference": group["matched_difference"].median(),
            "positive_difference_fraction": (
                group["matched_difference"] > 0
            ).mean()
        })

if not all_details:
    raise RuntimeError("No spatially matched comparisons were generated.")

details = pd.concat(all_details, ignore_index=True)
by_sequence = pd.DataFrame(sequence_results)

overall = (
    details.groupby("horizon_frames")
    .agg(
        matched_region_frames=("matched_difference", "size"),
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

details.to_csv(
    f"{OUT}/spatial_block_matched_details.csv",
    index=False
)

by_sequence.to_csv(
    f"{OUT}/spatial_block_matched_by_sequence.csv",
    index=False
)

overall.to_csv(
    f"{OUT}/spatial_block_matched_summary.csv",
    index=False
)

print("\n========== BLOCK-MATCHED SPATIAL ANALYSIS ==========")
print(overall.round(4).to_string(index=False))

print("\n========== RESULTS BY SEQUENCE ==========")
print(by_sequence.round(4).to_string(index=False))

print("\nTotal matched region-frame comparisons:", len(details))
print("Block size:", BLOCK_SIZE, "x", BLOCK_SIZE)
print("Outputs saved in:", OUT)
