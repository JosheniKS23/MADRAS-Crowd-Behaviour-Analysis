
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

INPUT_FEATURES = Path(
    r"D:\CV\results\features\validated_local_features_1A.csv"
)

INPUT_TRAJECTORIES = Path(
    r"D:\CV\results\movement_analysis\analysis_ready_1A.csv"
)

OUTPUT_FILE = Path(
    r"D:\CV\results\features\validated_local_features_with_alignment_1A.csv"
)

RADIUS = 2.0

print("Loading datasets...")

features = pd.read_csv(INPUT_FEATURES)
trajectories = pd.read_csv(INPUT_TRAJECTORIES)

# Retain observations with valid positions and headings.
valid = trajectories[
    trajectories["valid_smoothed_position"].astype(bool)
    & trajectories["valid_smoothed_velocity"].astype(bool)
].copy()

valid = valid.sort_values(["frame", "id"])

valid["focal_neighbour_alignment"] = np.nan

print("Valid trajectory observations:", len(valid))
print("Calculating directional alignment...")

for frame_number, (frame, group) in enumerate(
    valid.groupby("frame", sort=True), start=1
):
    indices = group.index.to_numpy()

    positions = group[
        ["smooth_x", "smooth_y"]
    ].to_numpy(dtype=float)

    headings = group[
        "smooth_heading"
    ].to_numpy(dtype=float)

    tree = cKDTree(positions)

    neighbour_lists = tree.query_ball_point(
        positions, r=RADIUS
    )

    alignment_values = np.full(
        len(group), np.nan, dtype=float
    )

    for i, neighbours in enumerate(neighbour_lists):

        # Exclude the focal pedestrian.
        neighbours = [
            j for j in neighbours if j != i
        ]

        if len(neighbours) == 0:
            continue

        neighbour_headings = headings[neighbours]

        # Mean cosine similarity between focal and
        # neighbouring pedestrian headings.
        differences = headings[i] - neighbour_headings

        alignment_values[i] = np.mean(
            np.cos(differences)
        )

    valid.loc[
        indices, "focal_neighbour_alignment"
    ] = alignment_values

    if frame_number % 500 == 0:
        print(
            f"Processed {frame_number}/"
            f"{valid['frame'].nunique()} frames"
        )

# Merge using pedestrian ID and frame.
alignment_data = valid[
    ["id", "frame", "focal_neighbour_alignment"]
].copy()

result = features.merge(
    alignment_data,
    on=["id", "frame"],
    how="left",
    validate="one_to_one"
)

# Directional disagreement relative to focal pedestrian.
result["focal_neighbour_disagreement"] = (
    1 - result["focal_neighbour_alignment"]
) / 2

print("\n========== ALIGNMENT SUMMARY ==========")

print(
    result[
        [
            "focal_neighbour_alignment",
            "focal_neighbour_disagreement"
        ]
    ].describe().round(4)
)

print("\nMissing alignment values:")
print(
    result[
        [
            "focal_neighbour_alignment",
            "focal_neighbour_disagreement"
        ]
    ].isna().sum()
)

print("\nChecking alignment bounds...")

print(
    "Minimum:",
    result["focal_neighbour_alignment"].min()
)

print(
    "Maximum:",
    result["focal_neighbour_alignment"].max()
)

result.to_csv(OUTPUT_FILE, index=False)

print("\nDirectional alignment extraction completed.")
print("Output observations:", len(result))
print("Saved to:", OUTPUT_FILE)
