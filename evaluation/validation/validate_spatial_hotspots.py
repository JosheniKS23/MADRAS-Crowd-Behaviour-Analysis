
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from shapely import wkt
from shapely.geometry import Point, Polygon, MultiPolygon, GeometryCollection
from shapely.ops import transform, unary_union

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\CV")

DATA_FILE = (
    ROOT / "results" / "behaviour_discovery"
    / "collective_behaviour_clusters_temporal_1A.csv"
)

GEOMETRY_FILE = ROOT / "Data_Madras" / "Geometry.csv"

OLD_OBSTACLE_FILE = (
    ROOT / "results" / "spatial_analysis"
    / "obstacle_proximity_1A.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "spatial_analysis"
    / "hotspot_validation_1A"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIME_WINDOW_SECONDS = 10
BOOTSTRAP_BLOCK_SECONDS = 5
N_BOOTSTRAPS = 1000
RANDOM_SEED = 42

SUPPORT_THRESHOLDS = [50, 100, 200]
MIN_WINDOW_SUPPORT = 10

# Verified affine transformation:
# X_RGF = 0.985976*x - 0.166870*y + 842502.290005
# Y_RGF = 0.166871*x + 0.985983*y + 6520336.659989

A = np.array([
    [0.985976, -0.166870],
    [0.166871,  0.985983]
])

OFFSET = np.array([842502.290005, 6520336.659989])
A_INV = np.linalg.inv(A)

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 1. LOAD AND VALIDATE DATA
# ============================================================

print("=" * 70)
print("SPATIAL HOTSPOT VALIDATION")
print("=" * 70)

df = pd.read_csv(DATA_FILE)
geometry_df = pd.read_csv(GEOMETRY_FILE)

required = [
    "frame", "mean_time", "grid_x", "grid_y",
    "region_center_x", "region_center_y",
    "pedestrian_count", "behaviour_cluster"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.dropna(subset=[
    "frame", "mean_time", "grid_x", "grid_y",
    "region_center_x", "region_center_y",
    "behaviour_cluster"
]).copy()

df["behaviour_cluster"] = df["behaviour_cluster"].astype(int)
df["cluster_1"] = (df["behaviour_cluster"] == 1).astype(int)

if not set(df["behaviour_cluster"].unique()).issubset({0, 1}):
    raise ValueError("Expected the current K=2 clustering labels: 0 and 1.")

global_prevalence = df["cluster_1"].mean()

print("Observations:", len(df))
print("Unique regions:", df[["grid_x", "grid_y"]].drop_duplicates().shape[0])
print("Unique frames:", df["frame"].nunique())
print(f"Global Cluster 1 prevalence: {global_prevalence:.4f}")


# ============================================================
# 2. WILSON CONFIDENCE INTERVAL
# ============================================================

def wilson_interval(successes, total, z=1.96):
    if total <= 0:
        return np.nan, np.nan

    p = successes / total
    denominator = 1 + z**2 / total

    centre = (p + z**2 / (2 * total)) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / total
            + z**2 / (4 * total**2)
        ) / denominator
    )

    return max(0, centre - margin), min(1, centre + margin)


# ============================================================
# 3. REGION-LEVEL SUPPORT AND PREVALENCE
# ============================================================

region_summary = (
    df.groupby(["grid_x", "grid_y"], as_index=False)
    .agg(
        center_x=("region_center_x", "mean"),
        center_y=("region_center_y", "mean"),
        observations=("cluster_1", "size"),
        cluster_1_count=("cluster_1", "sum"),
        mean_pedestrian_count=("pedestrian_count", "mean"),
        mean_speed=("mean_speed", "mean"),
        mean_direction_disagreement=(
            "regional_direction_disagreement", "mean"
        ),
        mean_local_density=("mean_local_density", "mean"),
        mean_focal_alignment=("mean_focal_alignment", "mean")
    )
)

region_summary["cluster_1_fraction"] = (
    region_summary["cluster_1_count"]
    / region_summary["observations"]
)

wilson = region_summary.apply(
    lambda r: wilson_interval(
        r["cluster_1_count"], r["observations"]
    ),
    axis=1
)

region_summary["wilson_lower"] = [x[0] for x in wilson]
region_summary["wilson_upper"] = [x[1] for x in wilson]


# ============================================================
# 4. TEMPORAL BLOCK BOOTSTRAP
# ============================================================

# Divide the timeline into 5-second blocks.
# Bootstrap whole blocks rather than individual observations.
# This partially accounts for within-block temporal dependence.

df["time_block"] = (
    np.floor(df["mean_time"] / BOOTSTRAP_BLOCK_SECONDS)
    .astype(int)
)

block_data = (
    df.groupby(
        ["grid_x", "grid_y", "time_block"],
        as_index=False
    )
    .agg(
        n=("cluster_1", "size"),
        successes=("cluster_1", "sum")
    )
)

bootstrap_lower = []
bootstrap_upper = []
bootstrap_block_counts = []

for _, region in region_summary.iterrows():

    blocks = block_data[
        (block_data["grid_x"] == region["grid_x"])
        & (block_data["grid_y"] == region["grid_y"])
    ]

    n_values = blocks["n"].to_numpy(dtype=float)
    success_values = blocks["successes"].to_numpy(dtype=float)

    number_of_blocks = len(blocks)
    bootstrap_block_counts.append(number_of_blocks)

    if number_of_blocks < 2:
        bootstrap_lower.append(np.nan)
        bootstrap_upper.append(np.nan)
        continue

    sampled_indices = rng.integers(
        0,
        number_of_blocks,
        size=(N_BOOTSTRAPS, number_of_blocks)
    )

    sampled_n = n_values[sampled_indices].sum(axis=1)
    sampled_success = success_values[sampled_indices].sum(axis=1)

    estimates = sampled_success / sampled_n

    bootstrap_lower.append(
        np.percentile(estimates, 2.5)
    )
    bootstrap_upper.append(
        np.percentile(estimates, 97.5)
    )

region_summary["temporal_blocks_observed"] = bootstrap_block_counts
region_summary["block_bootstrap_lower"] = bootstrap_lower
region_summary["block_bootstrap_upper"] = bootstrap_upper


# ============================================================
# 5. HOTSPOT SENSITIVITY TO OBSERVATION SUPPORT
# ============================================================

for threshold in SUPPORT_THRESHOLDS:

    sufficiently_supported = (
        region_summary["observations"] >= threshold
    )

    region_summary[f"supported_{threshold}"] = (
        sufficiently_supported
    )

    region_summary[f"hotspot_wilson_{threshold}"] = (
        sufficiently_supported
        & (region_summary["wilson_lower"] > global_prevalence)
    )

    region_summary[f"hotspot_block_{threshold}"] = (
        sufficiently_supported
        & (
            region_summary["block_bootstrap_lower"]
            > global_prevalence
        )
    )

sensitivity_rows = []

for threshold in SUPPORT_THRESHOLDS:

    supported = region_summary[
        region_summary[f"supported_{threshold}"]
    ]

    sensitivity_rows.append({
        "minimum_observations": threshold,
        "regions_supported": len(supported),
        "wilson_hotspots": int(
            supported[f"hotspot_wilson_{threshold}"].sum()
        ),
        "block_bootstrap_hotspots": int(
            supported[f"hotspot_block_{threshold}"].sum()
        )
    })

sensitivity = pd.DataFrame(sensitivity_rows)


# ============================================================
# 6. TEMPORAL CONSISTENCY BY REGION
# ============================================================

df["time_window"] = (
    np.floor(df["mean_time"] / TIME_WINDOW_SECONDS)
    .astype(int)
)

temporal = (
    df.groupby(
        ["grid_x", "grid_y", "time_window"],
        as_index=False
    )
    .agg(
        observations=("cluster_1", "size"),
        cluster_1_count=("cluster_1", "sum")
    )
)

temporal["cluster_1_fraction"] = (
    temporal["cluster_1_count"] / temporal["observations"]
)

temporal["window_start_seconds"] = (
    temporal["time_window"] * TIME_WINDOW_SECONDS
)

temporal["window_end_seconds"] = (
    temporal["window_start_seconds"] + TIME_WINDOW_SECONDS
)

temporal["sufficient_window_support"] = (
    temporal["observations"] >= MIN_WINDOW_SUPPORT
)

temporal["above_global_prevalence"] = (
    temporal["cluster_1_fraction"] > global_prevalence
)

temporal_supported = temporal[
    temporal["sufficient_window_support"]
]

temporal_consistency = (
    temporal_supported.groupby(
        ["grid_x", "grid_y"], as_index=False
    )
    .agg(
        supported_time_windows=("time_window", "nunique"),
        mean_window_cluster_1_fraction=(
            "cluster_1_fraction", "mean"
        ),
        std_window_cluster_1_fraction=(
            "cluster_1_fraction", "std"
        ),
        fraction_windows_above_global=(
            "above_global_prevalence", "mean"
        )
    )
)

region_summary = region_summary.merge(
    temporal_consistency,
    on=["grid_x", "grid_y"],
    how="left"
)


# ============================================================
# 7. LOAD AND TRANSFORM PHYSICAL GEOMETRY
# ============================================================

print("\nTransforming geometry into local trajectory coordinates...")

geometry_records = []
geometry_errors = []

def to_local_coordinates(x, y, z=None):
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)

    local_x = (
        A_INV[0, 0] * (x_arr - OFFSET[0])
        + A_INV[0, 1] * (y_arr - OFFSET[1])
    )

    local_y = (
        A_INV[1, 0] * (x_arr - OFFSET[0])
        + A_INV[1, 1] * (y_arr - OFFSET[1])
    )

    if z is None:
        return local_x, local_y

    return local_x, local_y, z


for index, row in geometry_df.iterrows():

    try:
        geom = wkt.loads(row["WKT"])

        if geom.is_empty:
            continue

        local_geom = transform(to_local_coordinates, geom)

        if not local_geom.is_valid:
            local_geom = local_geom.buffer(0)

        if local_geom.is_empty:
            continue

        geometry_records.append({
            "geometry_index": index,
            "type": str(row["Type"]),
            "geometry": local_geom
        })

    except Exception as exc:
        geometry_errors.append({
            "geometry_index": index,
            "type": str(row.get("Type", "Unknown")),
            "error": str(exc)
        })

print("Valid geometries:", len(geometry_records))
print("Geometry parsing errors:", len(geometry_errors))

if not geometry_records:
    raise RuntimeError("No valid geometries could be transformed.")

all_geometry = unary_union(
    [item["geometry"] for item in geometry_records]
)

# Calculate nearest physical geometry and its type for each region.
nearest_distances = []
nearest_types = []

for _, region in region_summary.iterrows():

    point = Point(region["center_x"], region["center_y"])

    distances = [
        (item["geometry"].distance(point), item["type"])
        for item in geometry_records
    ]

    distance, nearest_type = min(distances, key=lambda x: x[0])

    nearest_distances.append(distance)
    nearest_types.append(nearest_type)

region_summary["nearest_geometry_distance_m"] = nearest_distances
region_summary["nearest_geometry_type"] = nearest_types


# ============================================================
# 8. CROSS-CHECK EXISTING OBSTACLE PROXIMITY RESULTS
# ============================================================

if OLD_OBSTACLE_FILE.exists():

    old_obstacles = pd.read_csv(OLD_OBSTACLE_FILE)

    print("\nExisting obstacle proximity file:")
    print("Rows:", len(old_obstacles))
    print(
        "Minimum observed-position distance:",
        old_obstacles["distance_to_observed_position_m"].min()
    )

    print("\nExisting obstacle types:")
    print(old_obstacles["type"].value_counts().to_string())

else:
    print("\nExisting obstacle proximity file not found.")


# ============================================================
# 9. SAVE TABLES
# ============================================================

region_summary = region_summary.sort_values(
    "cluster_1_fraction",
    ascending=False
)

region_summary.to_csv(
    OUTPUT_DIR / "spatial_hotspot_validation.csv",
    index=False
)

temporal.to_csv(
    OUTPUT_DIR / "temporal_region_validation.csv",
    index=False
)

sensitivity.to_csv(
    OUTPUT_DIR / "hotspot_support_sensitivity.csv",
    index=False
)

pd.DataFrame(geometry_errors).to_csv(
    OUTPUT_DIR / "geometry_parsing_errors.csv",
    index=False
)


# ============================================================
# 10. GEOMETRY PLOTTING HELPER
# ============================================================

def add_geometry_outlines(ax):

    for item in geometry_records:

        geom = item["geometry"]

        if isinstance(geom, Polygon):
            polygons = [geom]
        elif isinstance(geom, MultiPolygon):
            polygons = list(geom.geoms)
        elif isinstance(geom, GeometryCollection):
            polygons = [
                g for g in geom.geoms
                if isinstance(g, Polygon)
            ]
        else:
            continue

        for polygon in polygons:

            x, y = polygon.exterior.xy

            ax.plot(
                x, y,
                linewidth=0.55,
                alpha=0.65,
                label="_nolegend_"
            )


def format_spatial_axes(ax, title):

    ax.set_title(title)
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)


# ============================================================
# 11. CLUSTER 1 PREVALENCE MAP
# ============================================================

fig, ax = plt.subplots(figsize=(11, 8))

scatter = ax.scatter(
    region_summary["center_x"],
    region_summary["center_y"],
    c=region_summary["cluster_1_fraction"],
    s=35 + 2 * np.sqrt(region_summary["observations"]),
    cmap="viridis",
    vmin=0,
    vmax=1,
    edgecolors="black",
    linewidths=0.4
)

add_geometry_outlines(ax)

plt.colorbar(
    scatter,
    ax=ax,
    label="Cluster 1 prevalence"
)

format_spatial_axes(
    ax,
    "Spatial Distribution of Cluster 1 Prevalence"
)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "cluster_1_prevalence_map.png",
    dpi=300
)
plt.close(fig)


# ============================================================
# 12. OBSERVATION SUPPORT MAP
# ============================================================

fig, ax = plt.subplots(figsize=(11, 8))

scatter = ax.scatter(
    region_summary["center_x"],
    region_summary["center_y"],
    c=region_summary["observations"],
    s=45,
    cmap="plasma",
    edgecolors="black",
    linewidths=0.4
)

add_geometry_outlines(ax)

plt.colorbar(
    scatter,
    ax=ax,
    label="Number of observations"
)

format_spatial_axes(
    ax,
    "Spatial Observation Support"
)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "spatial_observation_support.png",
    dpi=300
)
plt.close(fig)


# ============================================================
# 13. OBSTACLE OVERLAY AND BLOCK-BOOTSTRAP HOTSPOTS
# ============================================================

fig, ax = plt.subplots(figsize=(12, 9))

add_geometry_outlines(ax)

threshold = 100

supported = region_summary[
    region_summary[f"supported_{threshold}"]
]

scatter = ax.scatter(
    supported["center_x"],
    supported["center_y"],
    c=supported["cluster_1_fraction"],
    s=55 + 2 * np.sqrt(supported["observations"]),
    cmap="viridis",
    vmin=0,
    vmax=1,
    edgecolors="black",
    linewidths=0.5
)

hotspots = supported[
    supported[f"hotspot_block_{threshold}"]
]

ax.scatter(
    hotspots["center_x"],
    hotspots["center_y"],
    s=180,
    facecolors="none",
    edgecolors="red",
    linewidths=1.8,
    label="Block-bootstrap hotspot"
)

plt.colorbar(
    scatter,
    ax=ax,
    label="Cluster 1 prevalence"
)

ax.legend(loc="best")

format_spatial_axes(
    ax,
    "Support-Aware Hotspot and Physical Geometry Overlay"
)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "obstacle_hotspot_overlay.png",
    dpi=300
)
plt.close(fig)


# ============================================================
# 14. TEMPORAL EVOLUTION
# ============================================================

overall_temporal = (
    df.groupby("time_window", as_index=False)
    .agg(
        observations=("cluster_1", "size"),
        cluster_1_count=("cluster_1", "sum")
    )
)

overall_temporal["cluster_1_fraction"] = (
    overall_temporal["cluster_1_count"]
    / overall_temporal["observations"]
)

overall_temporal["time_seconds"] = (
    overall_temporal["time_window"] * TIME_WINDOW_SECONDS
)

overall_temporal.to_csv(
    OUTPUT_DIR / "overall_temporal_prevalence.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(
    overall_temporal["time_seconds"],
    overall_temporal["cluster_1_fraction"],
    marker="o",
    linewidth=1.8
)

ax.axhline(
    global_prevalence,
    linestyle="--",
    label="Overall prevalence"
)

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Cluster 1 prevalence")
ax.set_ylim(0, 1)
ax.set_title("Temporal Evolution of Cluster 1 Prevalence")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "temporal_cluster_1_evolution.png",
    dpi=300
)
plt.close(fig)


# ============================================================
# 15. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("SPATIAL HOTSPOT VALIDATION SUMMARY")
print("=" * 70)

print(f"Global Cluster 1 prevalence: {global_prevalence:.4f}")

print("\nObservation support:")
print(region_summary["observations"].describe().round(2))

print("\nHotspot sensitivity:")
print(sensitivity.to_string(index=False))

print("\nTop 10 regions by Cluster 1 prevalence:")
print(
    region_summary[
        [
            "grid_x", "grid_y", "observations",
            "cluster_1_fraction",
            "wilson_lower", "wilson_upper",
            "block_bootstrap_lower",
            "block_bootstrap_upper",
            "nearest_geometry_distance_m",
            "nearest_geometry_type"
        ]
    ].head(10).round(4).to_string(index=False)
)

print("\nTop 10 regions by block-bootstrap lower bound:")
print(
    region_summary.sort_values(
        "block_bootstrap_lower",
        ascending=False
    )[
        [
            "grid_x", "grid_y", "observations",
            "cluster_1_fraction",
            "block_bootstrap_lower",
            "block_bootstrap_upper",
            "nearest_geometry_distance_m"
        ]
    ].head(10).round(4).to_string(index=False)
)

print("\nTemporal consistency:")
print(
    region_summary[
        [
            "grid_x", "grid_y",
            "supported_time_windows",
            "fraction_windows_above_global"
        ]
    ].head(10).round(3).to_string(index=False)
)

print("\nOutputs saved to:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(" -", path.name)

print("\nCompleted. These are behaviour-prevalence results,")
print("not independently validated bottleneck-risk predictions.")
