
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path(
    r"D:\CV\results\movement_analysis\analysis_ready_1A.csv"
)

OUTPUT_DIR = Path(r"D:\CV\results\features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "local_features_1A.csv"

NEIGHBOUR_RADIUS = 2.0  # metres
MIN_NEIGHBOURS = 1

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading analysis-ready trajectories...")

df = pd.read_csv(INPUT_FILE)

# Only use observations with valid smoothed positions
# and velocities for this feature extraction stage.
valid = df[
    df["valid_smoothed_position"] &
    df["valid_smoothed_velocity"]
].copy()

valid = valid.sort_values(["frame", "id"])

print("Total input observations:", len(df))
print("Valid observations:", len(valid))
print("Neighbourhood radius:", NEIGHBOUR_RADIUS, "metres")

# --------------------------------------------------
# INITIALISE FEATURE COLUMNS
# --------------------------------------------------

valid["local_neighbour_count"] = 0
valid["local_density"] = np.nan
valid["local_mean_speed"] = np.nan
valid["local_speed_std"] = np.nan
valid["local_flow_coherence"] = np.nan
valid["local_direction_disagreement"] = np.nan

# Area of circular neighbourhood
neighbourhood_area = np.pi * NEIGHBOUR_RADIUS ** 2

# --------------------------------------------------
# FRAME-WISE SPATIAL ANALYSIS
# --------------------------------------------------

print("\nExtracting local crowd features...")

frame_groups = valid.groupby("frame", sort=True)

total_frames = len(frame_groups)

for frame_number, (frame, group) in enumerate(frame_groups, start=1):

    indices = group.index.to_numpy()

    positions = group[
        ["smooth_x", "smooth_y"]
    ].to_numpy(dtype=float)

    speeds = group["smooth_speed"].to_numpy(dtype=float)

    headings = group["smooth_heading"].to_numpy(dtype=float)

    # Build spatial index for this frame
    tree = cKDTree(positions)

    # Find neighbours within the chosen radius
    neighbour_lists = tree.query_ball_point(
        positions,
        r=NEIGHBOUR_RADIUS
    )

    neighbour_counts = []
    local_densities = []
    mean_speeds = []
    speed_stds = []
    flow_coherences = []
    direction_disagreements = []

    for i, neighbours in enumerate(neighbour_lists):

        # Exclude the pedestrian itself
        neighbours = [
            j for j in neighbours if j != i
        ]

        count = len(neighbours)

        neighbour_counts.append(count)

        # Observed local pedestrian density
        local_densities.append(
            count / neighbourhood_area
        )

        if count < MIN_NEIGHBOURS:

            mean_speeds.append(np.nan)
            speed_stds.append(np.nan)
            flow_coherences.append(np.nan)
            direction_disagreements.append(np.nan)

            continue

        neighbour_speed = speeds[neighbours]
        neighbour_heading = headings[neighbours]

        mean_speeds.append(
            np.mean(neighbour_speed)
        )

        speed_stds.append(
            np.std(neighbour_speed)
        )

        # Directional coherence:
        # 1 = aligned movement
        # 0 = strongly dispersed directions
        unit_x = np.cos(neighbour_heading)
        unit_y = np.sin(neighbour_heading)

        mean_x = np.mean(unit_x)
        mean_y = np.mean(unit_y)

        coherence = np.sqrt(
            mean_x ** 2 + mean_y ** 2
        )

        coherence = np.clip(coherence, 0.0, 1.0)

        flow_coherences.append(coherence)

        direction_disagreements.append(
            1.0 - coherence
        )

    # Store features
    valid.loc[indices, "local_neighbour_count"] = (
        neighbour_counts
    )

    valid.loc[indices, "local_density"] = (
        local_densities
    )

    valid.loc[indices, "local_mean_speed"] = (
        mean_speeds
    )

    valid.loc[indices, "local_speed_std"] = (
        speed_stds
    )

    valid.loc[indices, "local_flow_coherence"] = (
        flow_coherences
    )

    valid.loc[
        indices, "local_direction_disagreement"
    ] = direction_disagreements

    if frame_number % 500 == 0:
        print(
            f"Processed {frame_number}/{total_frames} frames"
        )

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

valid.to_csv(OUTPUT_FILE, index=False)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========== LOCAL FEATURE SUMMARY ==========")

feature_columns = [
    "local_neighbour_count",
    "local_density",
    "local_mean_speed",
    "local_speed_std",
    "local_flow_coherence",
    "local_direction_disagreement"
]

print(
    valid[feature_columns].describe().to_string()
)

print("\nMissing feature values:")

print(valid[feature_columns].isna().sum())

print("\nOutput observations:", len(valid))
print("Output file:", OUTPUT_FILE)

print("\nLocal feature extraction completed.")
