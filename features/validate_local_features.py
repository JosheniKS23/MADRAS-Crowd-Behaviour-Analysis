
from pathlib import Path
import numpy as np
import pandas as pd

INPUT_FILE = Path(
    r"D:\CV\results\features\local_features_1A.csv"
)

OUTPUT_FILE = Path(
    r"D:\CV\results\features\validated_local_features_1A.csv"
)

RADIUS = 2.0

print("Loading local feature dataset...")
df = pd.read_csv(INPUT_FILE)

print("Observations:", len(df))

# --------------------------------------------------
# 1. Calculate local observed density
# Includes focal pedestrian + neighbours
# --------------------------------------------------

neighbourhood_area = np.pi * RADIUS ** 2

df["local_observed_density"] = (
    df["local_neighbour_count"] + 1
) / neighbourhood_area

# --------------------------------------------------
# 2. Calculate focal-neighbour directional alignment
# --------------------------------------------------

print("Calculating focal-neighbour alignment...")

# The original feature file contains the focal
# pedestrian's smoothed heading.
# Neighbour headings are not stored, so we cannot
# calculate this feature from the current CSV alone.
#
# We will calculate it correctly in the next
# extraction step using the original frame groups.

# --------------------------------------------------
# 3. Validate existing feature values
# --------------------------------------------------

features = [
    "local_neighbour_count",
    "local_density",
    "local_observed_density",
    "local_mean_speed",
    "local_speed_std",
    "local_flow_coherence",
    "local_direction_disagreement",
]

print("\nFeature summary:")
print(df[features].describe().round(4))

print("\nMissing values:")
print(df[features].isna().sum())

print("\nNeighbour count distribution:")
print(df["local_neighbour_count"].value_counts(
    bins=[-1, 0, 5, 10, 15, 20, 30, 100]
).sort_index())

print("\nChecking coherence bounds...")
print(
    "Minimum:",
    df["local_flow_coherence"].min()
)
print(
    "Maximum:",
    df["local_flow_coherence"].max()
)

print("\nChecking density relationship...")
print(
    "Maximum density difference:",
    (
        df["local_observed_density"]
        - df["local_density"]
        - 1 / neighbourhood_area
    ).abs().max()
)

# --------------------------------------------------
# 4. Save validated dataset
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)

print("\nValidation completed.")
print("Saved to:", OUTPUT_FILE)
