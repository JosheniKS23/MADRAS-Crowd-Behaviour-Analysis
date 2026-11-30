
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu
from shapely import wkt
from shapely.geometry import (
    Point, Polygon, MultiPolygon, GeometryCollection
)
from shapely.ops import transform

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\CV")

DATA_FILE = (
    ROOT / "results" / "behaviour_discovery"
    / "collective_behaviour_clusters_temporal_1A.csv"
)

PREVIOUS_VALIDATION_FILE = (
    ROOT / "results" / "spatial_analysis"
    / "hotspot_validation_1A"
    / "spatial_hotspot_validation.csv"
)

GEOMETRY_FILE = ROOT / "Data_Madras" / "Geometry.csv"

OUTPUT_DIR = (
    ROOT / "results" / "spatial_analysis"
    / "refined_validation_1A"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_REGION_SUPPORT = 100
MIN_PERIOD_SUPPORT = 30

# Five non-overlapping temporal periods.
PERIOD_EDGES = [0, 40, 80, 120, 160, 220]

PERIOD_LABELS = [
    "0-40s",
    "40-80s",
    "80-120s",
    "120-160s",
    "160-220s"
]

# Previously verified affine transformation:
#
# X_RGF = 0.985976*x - 0.166870*y + 842502.290005
# Y_RGF = 0.166871*x + 0.985983*y + 6520336.659989

A = np.array([
    [0.985976, -0.166870],
    [0.166871,  0.985983]
])

OFFSET = np.array([
    842502.290005,
    6520336.659989
])

A_INV = np.linalg.inv(A)

# Plotting margin around the actual trajectory area.
MAP_PADDING_METRES = 8

# ============================================================
# 1. LOAD INPUTS
# ============================================================

print("=" * 75)
print("REFINED SPATIAL AND TEMPORAL VALIDATION")
print("=" * 75)

for path in [
    DATA_FILE,
    PREVIOUS_VALIDATION_FILE,
    GEOMETRY_FILE
]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

df = pd.read_csv(DATA_FILE)
previous = pd.read_csv(PREVIOUS_VALIDATION_FILE)
geometry_df = pd.read_csv(GEOMETRY_FILE)

required_columns = [
    "frame",
    "mean_time",
    "grid_x",
    "grid_y",
    "region_center_x",
    "region_center_y",
    "behaviour_cluster"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing trajectory columns: {missing}")

df = df.dropna(subset=required_columns).copy()

df["behaviour_cluster"] = (
    df["behaviour_cluster"].astype(int)
)

df["cluster_1"] = (
    df["behaviour_cluster"] == 1
).astype(int)

print("Observations:", len(df))
print("Frames:", df["frame"].nunique())
print("Regions:", df[["grid_x", "grid_y"]].drop_duplicates().shape[0])

# ============================================================
# 2. IDENTIFY PREVIOUS CANDIDATE HOTSPOTS
# ============================================================

candidate_column = "hotspot_block_100"

if candidate_column not in previous.columns:
    raise ValueError(
        f"Expected '{candidate_column}' in previous validation CSV. "
        "Please rerun validate_spatial_hotspots.py first."
    )

previous["grid_x"] = previous["grid_x"].astype(int)
previous["grid_y"] = previous["grid_y"].astype(int)

candidate_keys = set(
    zip(
        previous.loc[
            previous[candidate_column].astype(bool),
            "grid_x"
        ],
        previous.loc[
            previous[candidate_column].astype(bool),
            "grid_y"
        ]
    )
)

if not candidate_keys:
    raise RuntimeError(
        "No candidate hotspots found in the previous validation file."
    )

print("\nCandidate hotspot cells:")
for key in sorted(candidate_keys):
    print(" ", key)

# ============================================================
# 3. REGION-LEVEL DATASET
# ============================================================

region_metrics = [
    "mean_speed",
    "regional_mean_flow_speed",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment",
    "pedestrian_count"
]

aggregation = {
    "region_center_x": "mean",
    "region_center_y": "mean",
    "cluster_1": ["size", "sum"]
}

for col in region_metrics:
    if col in df.columns:
        aggregation[col] = "mean"

region = (
    df.groupby(["grid_x", "grid_y"])
    .agg(aggregation)
)

region.columns = [
    "_".join(c).strip("_") if isinstance(c, tuple) else c
    for c in region.columns
]

region = region.reset_index()

region = region.rename(columns={
    "region_center_x_mean": "center_x",
    "region_center_y_mean": "center_y",
    "cluster_1_size": "observations",
    "cluster_1_sum": "cluster_1_count"
})

region["cluster_1_fraction"] = (
    region["cluster_1_count"] / region["observations"]
)

region["candidate_hotspot"] = [
    (int(x), int(y)) in candidate_keys
    for x, y in zip(region["grid_x"], region["grid_y"])
]

region["support_group"] = np.where(
    region["observations"] >= MIN_REGION_SUPPORT,
    "Supported",
    "Low support"
)


# ============================================================
# 4. TEMPORAL PERIOD ASSIGNMENT
# ============================================================

# TopView_1A is recorded at 30 FPS.
# Use frame number to calculate elapsed recording time.
# Do not use mean_time here because it uses a reference-time
# convention rather than elapsed seconds from the first frame.

FPS = 30.0

df["elapsed_time_seconds"] = df["frame"] / FPS

print("\nElapsed recording time:")
print(
    "Minimum:", df["elapsed_time_seconds"].min(),
    "seconds"
)
print(
    "Maximum:", df["elapsed_time_seconds"].max(),
    "seconds"
)

df["time_period"] = pd.cut(
    df["elapsed_time_seconds"],
    bins=PERIOD_EDGES,
    labels=PERIOD_LABELS,
    right=False,
    include_lowest=True
)

outside_periods = df["time_period"].isna().sum()

if outside_periods:
    print(
        f"Warning: {outside_periods} observations fall "
        "outside configured time periods."
    )

period_df = df.dropna(subset=["time_period"]).copy()

print(
    "Observations assigned to temporal periods:",
    len(period_df)
)

# Overall Cluster 1 prevalence within each period.
period_baseline = (
    period_df.groupby("time_period", observed=True)
    .agg(
        total_observations=("cluster_1", "size"),
        total_cluster_1=("cluster_1", "sum")
    )
    .reset_index()
)

period_baseline["period_global_prevalence"] = (
    period_baseline["total_cluster_1"]
    / period_baseline["total_observations"]
)

# Region-level prevalence within each period.
temporal = (
    period_df.groupby(
        ["grid_x", "grid_y", "time_period"],
        observed=True,
        as_index=False
    )
    .agg(
        observations=("cluster_1", "size"),
        cluster_1_count=("cluster_1", "sum")
    )
)

temporal["cluster_1_fraction"] = (
    temporal["cluster_1_count"]
    / temporal["observations"]
)

temporal = temporal.merge(
    period_baseline[
        ["time_period", "period_global_prevalence"]
    ],
    on="time_period",
    how="left"
)

temporal["prevalence_excess"] = (
    temporal["cluster_1_fraction"]
    - temporal["period_global_prevalence"]
)

temporal["sufficient_support"] = (
    temporal["observations"] >= MIN_PERIOD_SUPPORT
)

temporal["elevated_prevalence"] = (
    temporal["sufficient_support"]
    & (temporal["prevalence_excess"] > 0)
)

temporal["candidate_hotspot"] = [
    (int(x), int(y)) in candidate_keys
    for x, y in zip(temporal["grid_x"], temporal["grid_y"])
]

print("\nTemporal observations:", len(temporal))
print("Temporal columns:", temporal.columns.tolist())
print("\nPeriod baseline:")
print(period_baseline.to_string(index=False))


# ============================================================
# 5. TEMPORAL HOTSPOT STABILITY
# ============================================================

stability = (
    temporal.groupby(
        ["grid_x", "grid_y"],
        observed=True
    )
    .agg(
        periods_observed=("time_period", "nunique"),
        supported_periods=("sufficient_support", "sum"),
        elevated_periods=("elevated_prevalence", "sum"),
        mean_prevalence=("cluster_1_fraction", "mean"),
        mean_prevalence_excess=("prevalence_excess", "mean"),
        median_prevalence_excess=("prevalence_excess", "median"),
        std_prevalence=("cluster_1_fraction", "std")
    )
    .reset_index()
)

stability["fraction_supported_periods_elevated"] = (
    stability["elevated_periods"]
    / stability["supported_periods"].replace(0, np.nan)
)

stability["candidate_hotspot"] = [
    (int(x), int(y)) in candidate_keys
    for x, y in zip(stability["grid_x"], stability["grid_y"])
]

stability["stability_category"] = np.select(
    [
        stability["supported_periods"] < 2,
        stability["fraction_supported_periods_elevated"] >= 0.75,
        stability["fraction_supported_periods_elevated"] >= 0.50
    ],
    [
        "Insufficient temporal support",
        "Frequently elevated",
        "Intermittently elevated"
    ],
    default="Rarely elevated"
)

# Add candidate labels and temporal summaries to region data.
region = region.merge(
    stability,
    on=["grid_x", "grid_y"],
    how="left",
    suffixes=("", "_temporal")
)

# Save detailed region-period results.
temporal.to_csv(
    OUTPUT_DIR / "temporal_hotspot_stability.csv",
    index=False
)

# ============================================================
# 6. GEOMETRY TRANSFORMATION
# ============================================================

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


geometry_records = []
geometry_errors = []

for index, row in geometry_df.iterrows():

    try:
        geom = wkt.loads(row["WKT"])

        if geom.is_empty:
            continue

        local_geom = transform(
            to_local_coordinates,
            geom
        )

        if not local_geom.is_valid:
            local_geom = local_geom.buffer(0)

        if local_geom.is_empty:
            continue

        geometry_records.append({
            "geometry_index": index,
            "type": str(row["Type"]).strip(),
            "geometry": local_geom
        })

    except Exception as exc:
        geometry_errors.append({
            "geometry_index": index,
            "type": str(row.get("Type", "Unknown")),
            "error": str(exc)
        })

print("\nValid geometries:", len(geometry_records))
print("Geometry errors:", len(geometry_errors))

if not geometry_records:
    raise RuntimeError("No usable geometry was transformed.")

# ============================================================
# 7. CATEGORY-WISE NEAREST GEOMETRY DISTANCES
# ============================================================

geometry_categories = sorted({
    item["type"] for item in geometry_records
})

distance_records = []

for _, row in region.iterrows():

    point = Point(
        row["center_x"],
        row["center_y"]
    )

    for category in geometry_categories:

        category_geometries = [
            item["geometry"]
            for item in geometry_records
            if item["type"] == category
        ]

        distances = [
            point.distance(geom)
            for geom in category_geometries
        ]

        nearest_distance = min(distances)

        distance_records.append({
            "grid_x": int(row["grid_x"]),
            "grid_y": int(row["grid_y"]),
            "candidate_hotspot": bool(row["candidate_hotspot"]),
            "geometry_category": category,
            "nearest_distance_m": nearest_distance
        })

distance_long = pd.DataFrame(distance_records)

distance_wide = distance_long.pivot(
    index=["grid_x", "grid_y"],
    columns="geometry_category",
    values="nearest_distance_m"
).reset_index()

distance_wide.columns = [
    str(c).replace(" ", "_").replace("/", "_")
    for c in distance_wide.columns
]

region = region.merge(
    distance_wide,
    on=["grid_x", "grid_y"],
    how="left"
)

distance_long.to_csv(
    OUTPUT_DIR / "obstacle_category_distances.csv",
    index=False
)

# ============================================================
# 8. HOTSPOT VERSUS CONTROL COMPARISON
# ============================================================

supported = region[
    region["observations"] >= MIN_REGION_SUPPORT
].copy()

hotspots = supported[
    supported["candidate_hotspot"]
].copy()

controls = supported[
    ~supported["candidate_hotspot"]
].copy()

print("\nSupported candidate hotspots:", len(hotspots))
print("Supported control regions:", len(controls))

comparison_features = [
    "cluster_1_fraction",
    "mean_speed_mean",
    "regional_mean_flow_speed_mean",
    "regional_direction_disagreement_mean",
    "mean_local_density_mean",
    "mean_local_speed_variation_mean",
    "mean_local_flow_coherence_mean",
    "mean_focal_alignment_mean",
    "pedestrian_count_mean"
]

# Add obstacle-distance comparisons.
for col in distance_wide.columns:
    if col not in ["grid_x", "grid_y"]:
        comparison_features.append(col)

comparison_records = []

for feature in comparison_features:

    if feature not in supported.columns:
        continue

    h = hotspots[feature].dropna().to_numpy(dtype=float)
    c = controls[feature].dropna().to_numpy(dtype=float)

    if len(h) == 0 or len(c) == 0:
        continue

    if len(h) >= 1 and len(c) >= 1:
        try:
            test = mannwhitneyu(
                h,
                c,
                alternative="two-sided",
                method="auto"
            )
            p_value = float(test.pvalue)
        except Exception:
            p_value = np.nan
    else:
        p_value = np.nan

    comparison_records.append({
        "feature": feature,
        "candidate_hotspot_n": len(h),
        "control_n": len(c),
        "hotspot_mean": np.mean(h),
        "control_mean": np.mean(c),
        "hotspot_median": np.median(h),
        "control_median": np.median(c),
        "median_difference": np.median(h) - np.median(c),
        "mann_whitney_p": p_value
    })

comparison = pd.DataFrame(comparison_records)

comparison.to_csv(
    OUTPUT_DIR / "hotspot_vs_control_comparison.csv",
    index=False
)

# ============================================================
# 9. ZOOMED OBSTACLE AND HOTSPOT MAP
# ============================================================

# Determine the actual observed region extent.
x_min = region["center_x"].min() - MAP_PADDING_METRES
x_max = region["center_x"].max() + MAP_PADDING_METRES
y_min = region["center_y"].min() - MAP_PADDING_METRES
y_max = region["center_y"].max() + MAP_PADDING_METRES

# Include only geometry intersecting the local plotting window.
from shapely.geometry import box

plot_bounds = box(x_min, y_min, x_max, y_max)

visible_geometry = [
    item for item in geometry_records
    if item["geometry"].intersects(plot_bounds)
]

fig, ax = plt.subplots(figsize=(12, 9))

# Plot geometry by category.
category_colors = plt.get_cmap("tab10")

for i, category in enumerate(geometry_categories):

    color = category_colors(i % 10)

    for item in visible_geometry:

        if item["type"] != category:
            continue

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
                x,
                y,
                color=color,
                linewidth=1.1,
                alpha=0.85,
                label=category
            )

# Plot supported regions.
supported = region[
    region["observations"] >= MIN_REGION_SUPPORT
]

scatter = ax.scatter(
    supported["center_x"],
    supported["center_y"],
    c=supported["cluster_1_fraction"],
    s=65,
    cmap="viridis",
    vmin=0,
    vmax=1,
    edgecolors="black",
    linewidths=0.6,
    zorder=5,
    label="Supported region"
)

# Mark candidate hotspots with red circles.
hotspots = supported[
    supported["candidate_hotspot"]
]

ax.scatter(
    hotspots["center_x"],
    hotspots["center_y"],
    s=220,
    facecolors="none",
    edgecolors="red",
    linewidths=2.0,
    zorder=7,
    label="Candidate hotspot"
)

# Label grid coordinates.
for _, row in hotspots.iterrows():

    ax.annotate(
        f"({int(row['grid_x'])},{int(row['grid_y'])})",
        (row["center_x"], row["center_y"]),
        xytext=(5, 6),
        textcoords="offset points",
        fontsize=8,
        color="darkred",
        weight="bold"
    )

plt.colorbar(
    scatter,
    ax=ax,
    label="Cluster 1 prevalence"
)

# Remove duplicate category entries from legend.
handles, labels = ax.get_legend_handles_labels()

unique = {}
for handle, label in zip(handles, labels):
    if label not in unique:
        unique[label] = handle

ax.legend(
    unique.values(),
    unique.keys(),
    loc="best",
    fontsize=8
)

ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_aspect("equal", adjustable="box")

ax.set_xlabel("Local X (m)")
ax.set_ylabel("Local Y (m)")
ax.set_title(
    "Zoomed Spatial Behaviour Map: Candidate Hotspots and Geometry"
)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "zoomed_obstacle_hotspot_map.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 10. TEMPORAL STABILITY PLOT
# ============================================================

candidate_temporal = temporal[
    temporal["candidate_hotspot"]
].copy()

if candidate_temporal.empty:
    raise RuntimeError(
        "No candidate hotspot observations were found in "
        "the temporal dataset. Check time-period assignment."
    )

fig, ax = plt.subplots(figsize=(11, 6))

for (gx, gy), group in candidate_temporal.groupby(
    ["grid_x", "grid_y"]
):

    group = group.copy()

    group["time_period"] = pd.Categorical(
        group["time_period"],
        categories=PERIOD_LABELS,
        ordered=True
    )

    group = group.sort_values("time_period")

    ax.plot(
        group["time_period"].astype(str),
        group["prevalence_excess"],
        marker="o",
        linewidth=1.5,
        label=f"({gx},{gy})"
    )

ax.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=1,
    label="Period global prevalence"
)

ax.set_xlabel("Elapsed recording period")
ax.set_ylabel(
    "Regional prevalence minus period global prevalence"
)

ax.set_title("Temporal Stability of Candidate Hotspots")
ax.grid(alpha=0.25)

ax.legend(
    title="Grid cell",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "candidate_hotspot_temporal_stability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 11. WRITE TEXT REPORT
# ============================================================

report_path = OUTPUT_DIR / "spatial_validation_report.txt"

with open(report_path, "w", encoding="utf-8") as f:

    f.write("=" * 75 + "\n")
    f.write("REFINED SPATIAL AND TEMPORAL VALIDATION REPORT\n")
    f.write("=" * 75 + "\n\n")

    f.write("DATA SUMMARY\n")
    f.write("-" * 75 + "\n")
    f.write(f"Observations: {len(df)}\n")
    f.write(f"Frames: {df['frame'].nunique()}\n")
    f.write(f"Regions: {len(region)}\n")
    f.write(
        f"Global Cluster 1 prevalence: "
        f"{df['cluster_1'].mean():.4f}\n"
    )

    f.write("\nCANDIDATE HOTSPOTS\n")
    f.write("-" * 75 + "\n")
    f.write(f"Number of candidates: {len(candidate_keys)}\n")

    for key in sorted(candidate_keys):
        f.write(f"Grid cell: {key}\n")

    f.write("\nTEMPORAL PERIOD BASELINES\n")
    f.write("-" * 75 + "\n")
    f.write(period_baseline.to_string(index=False))
    f.write("\n")

    f.write("\nTEMPORAL STABILITY\n")
    f.write("-" * 75 + "\n")
    f.write(
        stability[
            stability["candidate_hotspot"]
        ].to_string(index=False)
    )
    f.write("\n")

    f.write("\nHOTSPOT VERSUS CONTROL COMPARISON\n")
    f.write("-" * 75 + "\n")
    f.write(comparison.to_string(index=False))
    f.write("\n")

    f.write("\nGEOMETRY SUMMARY\n")
    f.write("-" * 75 + "\n")
    f.write(
        geometry_df["Type"].value_counts().to_string()
    )
    f.write("\n")

    f.write("\nGEOMETRIES VISIBLE IN ZOOMED MAP\n")
    f.write("-" * 75 + "\n")
    f.write(
        pd.Series(
            [item["type"] for item in visible_geometry]
        ).value_counts().to_string()
    )
    f.write("\n")

    f.write("\nGEOMETRY PARSING ERRORS\n")
    f.write("-" * 75 + "\n")
    f.write(f"Errors: {len(geometry_errors)}\n")

    for error in geometry_errors:
        f.write(str(error) + "\n")

    f.write("\nINTERPRETATION LIMITATIONS\n")
    f.write("-" * 75 + "\n")
    f.write(
        "1. Candidate hotspots are inherited from the previous "
        "5-second block-bootstrap analysis.\n"
    )
    f.write(
        "2. Candidate hotspots are not independently verified "
        "bottlenecks or safety-risk locations.\n"
    )
    f.write(
        "3. Temporal periods are descriptive validation units; "
        "they are not independent experimental replicates.\n"
    )
    f.write(
        "4. Mann-Whitney tests are exploratory because the number "
        "of spatial regions is limited and spatial dependence "
        "may be present.\n"
    )
    f.write(
        "5. Distance to geometry does not establish that an "
        "obstacle caused the observed behaviour.\n"
    )

# ============================================================
# 12. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("REFINED VALIDATION COMPLETE")
print("=" * 75)

print("\nTemporal period baselines:")
print(
    period_baseline.round(4).to_string(index=False)
)

print("\nCandidate hotspot temporal stability:")
print(
    stability[
        stability["candidate_hotspot"]
    ][
        [
            "grid_x",
            "grid_y",
            "supported_periods",
            "elevated_periods",
            "fraction_supported_periods_elevated",
            "stability_category"
        ]
    ].round(3).to_string(index=False)
)

print("\nHotspot versus control:")
if not comparison.empty:
    print(
        comparison[
            [
                "feature",
                "hotspot_median",
                "control_median",
                "median_difference",
                "mann_whitney_p"
            ]
        ].round(4).to_string(index=False)
    )

print("\nGeometry visible in zoomed map:")
print(
    pd.Series(
        [item["type"] for item in visible_geometry]
    ).value_counts().to_string()
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(" -", path.name)

print("\nNo bottleneck-risk or safety claim is made by this analysis.")
