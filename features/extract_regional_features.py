
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    r"D:\CV\results\features\validated_local_features_with_alignment_1A.csv"
)

OUTPUT_DIR = Path(r"D:\CV\results\features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "regional_features_1A.csv"
SUMMARY_FILE = OUTPUT_DIR / "regional_feature_summary_1A.csv"

# Experimental spatial resolution.
GRID_SIZE = 1.0  # metres

print("=" * 65)
print("REGIONAL CROWD FEATURE EXTRACTION")
print("=" * 65)

print("\nLoading local feature dataset...")

df = pd.read_csv(INPUT_FILE)

print("Total observations:", len(df))

# ============================================================
# 1. VALIDATE AND FILTER OBSERVATIONS
# ============================================================

required_columns = [
    "id",
    "frame",
    "t",
    "smooth_x",
    "smooth_y",
    "smooth_speed",
    "smooth_heading",
    "local_density",
    "local_speed_std",
    "local_flow_coherence",
    "focal_neighbour_alignment"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

valid = df[
    df["valid_smoothed_position"].eq(True)
    & df["valid_smoothed_velocity"].eq(True)
].copy()

valid = valid.replace([np.inf, -np.inf], np.nan)

valid = valid.dropna(
    subset=[
        "smooth_x",
        "smooth_y",
        "smooth_speed",
        "smooth_heading"
    ]
)

print("Valid observations:", len(valid))

# ============================================================
# 2. DEFINE SPATIAL GRID
# ============================================================

# Grid origin is anchored to the minimum observed coordinates.
# This ensures all observations fall into a defined grid cell.

x_min = np.floor(valid["smooth_x"].min() / GRID_SIZE) * GRID_SIZE
y_min = np.floor(valid["smooth_y"].min() / GRID_SIZE) * GRID_SIZE

valid["grid_x"] = np.floor(
    (valid["smooth_x"] - x_min) / GRID_SIZE
).astype(int)

valid["grid_y"] = np.floor(
    (valid["smooth_y"] - y_min) / GRID_SIZE
).astype(int)

# Calculate cell centres in local coordinates.
valid["region_center_x"] = (
    x_min + (valid["grid_x"] + 0.5) * GRID_SIZE
)

valid["region_center_y"] = (
    y_min + (valid["grid_y"] + 0.5) * GRID_SIZE
)

GRID_AREA = GRID_SIZE ** 2

print("\n========== GRID CONFIGURATION ==========")

print("Grid resolution:", GRID_SIZE, "m x", GRID_SIZE, "m")
print("Grid origin X:", x_min)
print("Grid origin Y:", y_min)

print("Number of X cells:", valid["grid_x"].nunique())
print("Number of Y cells:", valid["grid_y"].nunique())

print(
    "Total occupied spatial cells:",
    valid[["grid_x", "grid_y"]].drop_duplicates().shape[0]
)

# ============================================================
# 3. CALCULATE VELOCITY COMPONENTS
# ============================================================

# Assumes smooth_heading is measured in radians,
# with heading = atan2(vy, vx).

valid["velocity_x"] = (
    valid["smooth_speed"] * np.cos(valid["smooth_heading"])
)

valid["velocity_y"] = (
    valid["smooth_speed"] * np.sin(valid["smooth_heading"])
)

# Unit direction vectors.
valid["direction_x"] = np.cos(valid["smooth_heading"])
valid["direction_y"] = np.sin(valid["smooth_heading"])

# ============================================================
# 4. AGGREGATE REGIONAL FEATURES
# ============================================================

print("\nExtracting regional features...")

group_columns = [
    "frame",
    "grid_x",
    "grid_y"
]

grouped = valid.groupby(
    group_columns,
    sort=True
)

regional = grouped.agg(
    pedestrian_count=("id", "nunique"),

    mean_speed=("smooth_speed", "mean"),
    speed_std=("smooth_speed", "std"),
    maximum_speed=("smooth_speed", "max"),

    mean_velocity_x=("velocity_x", "mean"),
    mean_velocity_y=("velocity_y", "mean"),

    mean_direction_x=("direction_x", "mean"),
    mean_direction_y=("direction_y", "mean"),

    mean_local_density=("local_density", "mean"),
    mean_local_speed_variation=("local_speed_std", "mean"),

    mean_local_flow_coherence=(
        "local_flow_coherence", "mean"
    ),

    mean_focal_alignment=(
        "focal_neighbour_alignment", "mean"
    ),

    mean_time=("t", "mean")

).reset_index()

# ============================================================
# 5. DERIVE REGIONAL CROWD FEATURES
# ============================================================

print("Calculating derived regional measurements...")

# Tracked pedestrian density per nominal grid-cell area.
regional["regional_density"] = (
    regional["pedestrian_count"] / GRID_AREA
)

# Regional mean velocity magnitude.
regional["regional_mean_flow_speed"] = np.sqrt(
    regional["mean_velocity_x"] ** 2
    + regional["mean_velocity_y"] ** 2
)

# Collective directional coherence.
regional["regional_flow_coherence"] = np.sqrt(
    regional["mean_direction_x"] ** 2
    + regional["mean_direction_y"] ** 2
)

# Numerical protection.
regional["regional_flow_coherence"] = (
    regional["regional_flow_coherence"].clip(0, 1)
)

regional["regional_direction_disagreement"] = (
    1 - regional["regional_flow_coherence"]
)

# Mean direction of the regional flow, in radians.
regional["regional_flow_direction"] = np.arctan2(
    regional["mean_velocity_y"],
    regional["mean_velocity_x"]
)

# Convert grid indices into region centre coordinates.
regional["region_center_x"] = (
    x_min + (regional["grid_x"] + 0.5) * GRID_SIZE
)

regional["region_center_y"] = (
    y_min + (regional["grid_y"] + 0.5) * GRID_SIZE
)

# ============================================================
# 6. ORGANIZE OUTPUT
# ============================================================

regional = regional.sort_values(
    ["frame", "grid_x", "grid_y"]
).reset_index(drop=True)

# Reorder important columns.
output_columns = [
    "frame",
    "mean_time",
    "grid_x",
    "grid_y",
    "region_center_x",
    "region_center_y",

    "pedestrian_count",
    "regional_density",

    "mean_speed",
    "speed_std",
    "maximum_speed",

    "mean_velocity_x",
    "mean_velocity_y",
    "regional_mean_flow_speed",

    "regional_flow_direction",
    "regional_flow_coherence",
    "regional_direction_disagreement",

    "mean_local_density",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment"
]

regional = regional[output_columns]

# ============================================================
# 7. GENERATE SUMMARY STATISTICS
# ============================================================

print("\n========== REGIONAL FEATURE SUMMARY ==========")

summary_columns = [
    "pedestrian_count",
    "regional_density",
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_flow_coherence",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_focal_alignment"
]

print(
    regional[summary_columns]
    .describe()
    .round(4)
)

# ============================================================
# 8. FRAME AND REGION STATISTICS
# ============================================================

print("\n========== SPATIAL STATISTICS ==========")

print("Regional observations:", len(regional))

print(
    "Unique occupied regions:",
    regional[["grid_x", "grid_y"]].drop_duplicates().shape[0]
)

print(
    "Frames represented:",
    regional["frame"].nunique()
)

print(
    "Average occupied regions per frame:",
    regional.groupby("frame").size().mean()
)

print(
    "Maximum pedestrians in one region:",
    regional["pedestrian_count"].max()
)

print(
    "Maximum regional density:",
    regional["regional_density"].max()
)

# ============================================================
# 9. CHECK MISSING VALUES
# ============================================================

print("\n========== MISSING VALUE CHECK ==========")

print(regional.isna().sum())

# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

regional.to_csv(OUTPUT_FILE, index=False)

summary = regional[summary_columns].describe().T
summary.to_csv(SUMMARY_FILE)

print("\n========== OUTPUT ==========")

print("Regional dataset shape:", regional.shape)
print("Regional feature file:", OUTPUT_FILE)
print("Summary file:", SUMMARY_FILE)

print("\nRegional feature extraction completed successfully.")
