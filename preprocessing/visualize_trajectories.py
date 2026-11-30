
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_DIR = Path(r"D:\CV\Data_Madras\TopView_trajectories")
OUTPUT_DIR = Path(r"D:\CV\results\trajectory_visualization")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILE_PATH = DATA_DIR / "TopView_1A.txt"

COLUMNS = [
    "id", "frame", "x", "y", "z",
    "id_global", "t", "x_RGF", "y_RGF"
]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading TopView_1A...")

df = pd.read_csv(
    FILE_PATH,
    sep=r"\s+",
    comment="#",
    header=None,
    names=COLUMNS
)

df = df.sort_values(["id", "frame"]).reset_index(drop=True)

print("\nDataset loaded successfully")
print("Observations:", len(df))
print("Pedestrians:", df["id"].nunique())
print("Frames:", df["frame"].min(), "to", df["frame"].max())


# --------------------------------------------------
# 1. SPATIAL DISTRIBUTION
# --------------------------------------------------

print("\nGenerating spatial distribution...")

plt.figure(figsize=(10, 7))

plt.scatter(
    df["x"],
    df["y"],
    s=1,
    alpha=0.15
)

plt.xlabel("X position (metres)")
plt.ylabel("Y position (metres)")
plt.title("Pedestrian Spatial Distribution - TopView 1A")
plt.axis("equal")
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "spatial_distribution.png", dpi=300)
plt.close()


# --------------------------------------------------
# 2. INDIVIDUAL TRAJECTORIES
# --------------------------------------------------

print("Generating individual trajectories...")

plt.figure(figsize=(12, 8))

# Select 30 pedestrians with the longest tracks
track_lengths = df.groupby("id").size()

selected_ids = track_lengths.nlargest(30).index

for pedestrian_id in selected_ids:

    person = df[df["id"] == pedestrian_id]

    plt.plot(
        person["x"],
        person["y"],
        linewidth=0.8,
        alpha=0.7
    )

    plt.scatter(
        person["x"].iloc[0],
        person["y"].iloc[0],
        s=10
    )

plt.xlabel("X position (metres)")
plt.ylabel("Y position (metres)")
plt.title("Individual Pedestrian Trajectories - TopView 1A")
plt.axis("equal")
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "individual_trajectories.png", dpi=300)
plt.close()


# --------------------------------------------------
# 3. PEDESTRIAN COUNT OVER TIME
# --------------------------------------------------

print("Generating pedestrian count over time...")

frame_counts = (
    df.groupby("frame")["id"]
    .nunique()
    .reset_index(name="pedestrian_count")
)

plt.figure(figsize=(12, 5))

plt.plot(
    frame_counts["frame"] / 30,
    frame_counts["pedestrian_count"]
)

plt.xlabel("Time (seconds)")
plt.ylabel("Visible pedestrian count")
plt.title("Pedestrian Count Over Time - TopView 1A")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "pedestrian_count_over_time.png", dpi=300)
plt.close()


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\nVisualisation completed!")

print("\nSaved files:")
for file in OUTPUT_DIR.iterdir():
    print(file)

print("\nFrame count statistics:")
print(frame_counts["pedestrian_count"].describe())
