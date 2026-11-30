
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_FILE = Path(
    r"D:\CV\results\features\regional_features_1A.csv"
)

OUTPUT_DIR = Path(r"D:\CV\results\spatial_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_IMAGE = OUTPUT_DIR / "regional_feature_heatmaps_1A.png"

GRID_SIZE = 1.0

print("Loading regional features...")
df = pd.read_csv(INPUT_FILE)

total_frames = df["frame"].nunique()

# Complete spatial grid, including unoccupied cells.
x_values = np.sort(df["grid_x"].unique())
y_values = np.sort(df["grid_y"].unique())

grid_x = np.arange(x_values.min(), x_values.max() + 1)
grid_y = np.arange(y_values.min(), y_values.max() + 1)

# --------------------------------------------------
# 1. Average density across ALL frames
# Empty cells in a frame contribute zero.
# --------------------------------------------------

density = (
    df.groupby(["grid_y", "grid_x"])["pedestrian_count"]
    .sum()
    / total_frames
)

density_map = density.unstack()

density_map = density_map.reindex(
    index=grid_y,
    columns=grid_x,
    fill_value=0
).fillna(0)

# --------------------------------------------------
# 2. Average speed where pedestrians were observed
# --------------------------------------------------

speed_map = (
    df.groupby(["grid_y", "grid_x"])["mean_speed"]
    .mean()
    .unstack()
)

speed_map = speed_map.reindex(
    index=grid_y,
    columns=grid_x
)

# --------------------------------------------------
# 3. Regional flow coherence
# Only include cells containing at least 2 pedestrians.
# --------------------------------------------------

multi = df[df["pedestrian_count"] >= 2].copy()

coherence_map = (
    multi.groupby(["grid_y", "grid_x"])[
        "regional_flow_coherence"
    ]
    .mean()
    .unstack()
)

coherence_map = coherence_map.reindex(
    index=grid_y,
    columns=grid_x
)

# Number of multi-pedestrian observations supporting
# each coherence estimate.
support_map = (
    multi.groupby(["grid_y", "grid_x"])
    .size()
    .unstack()
    .reindex(index=grid_y, columns=grid_x)
    .fillna(0)
)

# --------------------------------------------------
# 4. Plot heatmaps
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(19, 6))

plots = [
    (
        density_map,
        "Time-averaged observed density",
        "Pedestrians / m²",
        "viridis"
    ),
    (
        speed_map,
        "Mean pedestrian speed",
        "Speed (m/s)",
        "plasma"
    ),
    (
        coherence_map,
        "Regional flow coherence\n(2+ pedestrians only)",
        "Coherence (0–1)",
        "coolwarm"
    )
]

for ax, (data, title, colorbar_label, cmap) in zip(
    axes, plots
):
    image = ax.imshow(
        data.to_numpy(),
        origin="lower",
        aspect="equal",
        cmap=cmap,
        interpolation="nearest"
    )

    ax.set_title(title)
    ax.set_xlabel("Grid X index")
    ax.set_ylabel("Grid Y index")

    ax.set_xticks(range(len(data.columns)))
    ax.set_xticklabels(data.columns)

    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(data.index)

    fig.colorbar(
        image,
        ax=ax,
        label=colorbar_label,
        fraction=0.046,
        pad=0.04
    )

plt.suptitle(
    "MADRAS TopView 1A: Regional Crowd Feature Maps",
    fontsize=15
)

plt.tight_layout()
plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches="tight")
plt.close()

# --------------------------------------------------
# 5. Report regional support
# --------------------------------------------------

print("\n========== VISUALIZATION SUMMARY ==========")

print("Total frames:", total_frames)
print("Grid dimensions:", len(grid_x), "x", len(grid_y))

print(
    "Regions with multi-pedestrian observations:",
    len(multi[["grid_x", "grid_y"]].drop_duplicates())
)

print(
    "Multi-pedestrian region-frame observations:",
    len(multi)
)

print("\nCoherence support counts:")
print(support_map.stack().describe())

print("\nSaved visualization:")
print(OUTPUT_IMAGE)

print("\nRegional visualization completed.")
