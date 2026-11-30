
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT = Path(
    r"D:\CV\results\behaviour_discovery"
    r"\collective_behaviour_clusters_temporal_1A.csv"
)

OUTPUT = Path(
    r"D:\CV\results\spatial_analysis"
    r"\behaviour_states_1A"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FPS = 30
TIME_WINDOW_SECONDS = 10

# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

print("=" * 70)
print("SPATIAL BEHAVIOUR-STATE VISUALISATION")
print("=" * 70)

df = pd.read_csv(INPUT)

required = [
    "frame",
    "grid_x",
    "grid_y",
    "region_center_x",
    "region_center_y",
    "behaviour_cluster"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

df["frame"] = df["frame"].astype(int)
df["behaviour_cluster"] = df["behaviour_cluster"].astype(int)

if not set(df["behaviour_cluster"].unique()).issubset({0, 1}):
    raise ValueError("Expected behaviour labels 0 and 1.")

print("\nTotal observations:", len(df))
print("Unique regions:", df[["grid_x", "grid_y"]].drop_duplicates().shape[0])
print("Unique frames:", df["frame"].nunique())

print("\nOverall behaviour distribution:")
print(
    df["behaviour_cluster"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
)

# ============================================================
# 3. AGGREGATE SPATIAL BEHAVIOUR
# ============================================================

spatial = (
    df.groupby(["grid_x", "grid_y"])
    .agg(
        center_x=("region_center_x", "mean"),
        center_y=("region_center_y", "mean"),
        observations=("behaviour_cluster", "size"),
        cluster_0_count=("behaviour_cluster", lambda x: (x == 0).sum()),
        cluster_1_count=("behaviour_cluster", lambda x: (x == 1).sum()),
        cluster_1_fraction=("behaviour_cluster", "mean")
    )
    .reset_index()
)

spatial["cluster_0_fraction"] = 1 - spatial["cluster_1_fraction"]

spatial["dominant_state"] = np.where(
    spatial["cluster_1_fraction"] >= 0.5,
    1,
    0
)

spatial_path = OUTPUT / "spatial_behaviour_summary.csv"
spatial.to_csv(spatial_path, index=False)

print("\nSpatial summary:")
print(spatial.describe().round(3))

# ============================================================
# 4. PLOT 1: DOMINANT BEHAVIOUR STATE
# ============================================================

fig, ax = plt.subplots(figsize=(11, 7))

scatter = ax.scatter(
    spatial["center_x"],
    spatial["center_y"],
    c=spatial["dominant_state"],
    cmap="coolwarm",
    vmin=0,
    vmax=1,
    s=350,
    marker="s",
    edgecolors="black",
    linewidths=0.5
)

cbar = plt.colorbar(scatter, ax=ax, ticks=[0, 1])
cbar.ax.set_yticklabels([
    "Cluster 0",
    "Cluster 1"
])

ax.set_title(
    "Dominant Crowd Behaviour State by Spatial Region"
)

ax.set_xlabel("Local X coordinate (m)")
ax.set_ylabel("Local Y coordinate (m)")

ax.set_aspect("equal", adjustable="box")
ax.grid(alpha=0.25)

plt.tight_layout()

fig.savefig(
    OUTPUT / "dominant_behaviour_state_map.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 5. PLOT 2: CLUSTER 1 OCCURRENCE
# ============================================================

fig, ax = plt.subplots(figsize=(11, 7))

scatter = ax.scatter(
    spatial["center_x"],
    spatial["center_y"],
    c=spatial["cluster_1_fraction"],
    cmap="magma",
    vmin=0,
    vmax=1,
    s=350,
    marker="s",
    edgecolors="black",
    linewidths=0.5
)

cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label("Fraction of Cluster 1 observations")

ax.set_title(
    "Spatial Frequency of Slower, Less-Aligned Behaviour"
)

ax.set_xlabel("Local X coordinate (m)")
ax.set_ylabel("Local Y coordinate (m)")

ax.set_aspect("equal", adjustable="box")
ax.grid(alpha=0.25)

plt.tight_layout()

fig.savefig(
    OUTPUT / "cluster_1_spatial_frequency.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 6. PLOT 3: TEMPORAL BEHAVIOUR DISTRIBUTION
# ============================================================

first_frame = df["frame"].min()

df["elapsed_seconds"] = (
    df["frame"] - first_frame
) / FPS

df["time_window"] = (
    df["elapsed_seconds"] // TIME_WINDOW_SECONDS
).astype(int)

temporal = (
    df.groupby("time_window")
    .agg(
        observations=("behaviour_cluster", "size"),
        cluster_1_fraction=("behaviour_cluster", "mean"),
        mean_time=("elapsed_seconds", "mean")
    )
    .reset_index()
)

temporal["cluster_1_percentage"] = (
    temporal["cluster_1_fraction"] * 100
)

temporal_path = OUTPUT / "temporal_behaviour_summary.csv"
temporal.to_csv(temporal_path, index=False)

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    temporal["mean_time"],
    temporal["cluster_1_percentage"],
    marker="o",
    linewidth=2
)

ax.set_title(
    "Temporal Evolution of Cluster 1 Behaviour"
)

ax.set_xlabel("Elapsed time from first observed frame (seconds)")
ax.set_ylabel("Cluster 1 observations (%)")

ax.set_ylim(0, 100)
ax.grid(alpha=0.3)

plt.tight_layout()

fig.savefig(
    OUTPUT / "temporal_behaviour_distribution.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 7. PRINT RESULTS
# ============================================================

print("\nTemporal behaviour summary:")
print(
    temporal[
        [
            "mean_time",
            "observations",
            "cluster_1_percentage"
        ]
    ].round(2).to_string(index=False)
)

print("\nFiles generated:")
for path in sorted(OUTPUT.iterdir()):
    print(path)

print("\nSPATIAL BEHAVIOUR ANALYSIS COMPLETED.")
