
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from shapely import wkt
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, MultiPolygon, Point

DATA_DIR = Path(r"D:\CV\Data_Madras")

TRAJECTORY_FILE = Path(
    r"D:\CV\results\movement_analysis\analysis_ready_1A.csv"
)

GEOMETRY_FILE = DATA_DIR / "Geometry.csv"

OUTPUT_DIR = Path(r"D:\CV\results\spatial_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_IMAGE = OUTPUT_DIR / "topview_1A_spatial_environment.png"

# Transformation coefficients from the verified
# local-to-RGF affine transformation.
a = 0.985976219
b = -0.166869696
d = 0.166870879
e = 0.985982553
x_offset = 842502.290005
y_offset = 6520336.659989

# Shapely affine order:
# [a, b, d, e, xoff, yoff]
transform_params = [
    a, b, d, e, x_offset, y_offset
]

print("Loading trajectories...")
df = pd.read_csv(TRAJECTORY_FILE)

valid = df[
    df["valid_smoothed_position"].astype(bool)
].copy()

# Transform local smoothed coordinates into RGF-93.
local_points = np.column_stack([
    valid["smooth_x"].to_numpy(),
    valid["smooth_y"].to_numpy()
])

global_points = np.column_stack([
    a * local_points[:, 0] + b * local_points[:, 1] + x_offset,
    d * local_points[:, 0] + e * local_points[:, 1] + y_offset
])

valid["global_x"] = global_points[:, 0]
valid["global_y"] = global_points[:, 1]

# Create trajectory observation area.
trajectory_min_x = valid["global_x"].min()
trajectory_max_x = valid["global_x"].max()
trajectory_min_y = valid["global_y"].min()
trajectory_max_y = valid["global_y"].max()

trajectory_area = (
    trajectory_min_x,
    trajectory_max_x,
    trajectory_min_y,
    trajectory_max_y
)

print("\nTrajectory global bounds:")
print(trajectory_area)

print("\nLoading geometry...")
geometry_df = pd.read_csv(GEOMETRY_FILE)

fig, ax = plt.subplots(figsize=(14, 10))

# Plot each geometry feature.
geometry_summary = {}

for _, row in geometry_df.iterrows():

    category = str(row["Type"])

    try:
        geom = wkt.loads(row["WKT"])
    except Exception:
        continue

    # Geometry is already in the projected coordinate system.
    # Extract polygon boundaries for visualization.
    geometries = []

    if isinstance(geom, Polygon):
        geometries = [geom]

    elif isinstance(geom, MultiPolygon):
        geometries = list(geom.geoms)

    intersects = geom.intersects(
        Point(
            (trajectory_min_x + trajectory_max_x) / 2,
            (trajectory_min_y + trajectory_max_y) / 2
        )
    )

    # Count features whose bounding boxes overlap
    # the pedestrian observation bounds.
    bounds = geom.bounds

    bbox_overlap = not (
        bounds[2] < trajectory_min_x
        or bounds[0] > trajectory_max_x
        or bounds[3] < trajectory_min_y
        or bounds[1] > trajectory_max_y
    )

    geometry_summary.setdefault(
        category,
        {"total": 0, "bbox_overlap": 0}
    )

    geometry_summary[category]["total"] += 1

    if bbox_overlap:
        geometry_summary[category]["bbox_overlap"] += 1

    for polygon in geometries:

        x, y = polygon.exterior.xy

        if bbox_overlap:
            ax.fill(
                x, y,
                alpha=0.65,
                label=category if category not in ax.get_legend_handles_labels()[1] else None
            )
        else:
            ax.plot(x, y, linewidth=0.5, alpha=0.25)

# Plot trajectory positions.
# Randomly sample observations to keep the figure readable.
sample = valid.sample(
    n=min(15000, len(valid)),
    random_state=42
)

scatter = ax.scatter(
    sample["global_x"],
    sample["global_y"],
    s=2,
    alpha=0.35,
    label="Pedestrian observations"
)

# Draw observation bounds.
ax.set_xlim(
    trajectory_min_x - 1,
    trajectory_max_x + 1
)

ax.set_ylim(
    trajectory_min_y - 1,
    trajectory_max_y + 1
)

ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("RGF-93 X (metres)")
ax.set_ylabel("RGF-93 Y (metres)")
ax.set_title(
    "MADRAS TopView 1A: Pedestrian Trajectories and Environment"
)

ax.grid(True, alpha=0.2)
ax.legend(loc="best", fontsize=8)

plt.tight_layout()
plt.savefig(OUTPUT_IMAGE, dpi=300)
plt.close()

print("\n========== GEOMETRY SUMMARY ==========")

for category, stats in geometry_summary.items():
    print(
        f"{category}: total={stats['total']}, "
        f"bounding-box overlaps={stats['bbox_overlap']}"
    )

print("\nVisualization saved:")
print(OUTPUT_IMAGE)

print("\nSpatial visualization completed.")
