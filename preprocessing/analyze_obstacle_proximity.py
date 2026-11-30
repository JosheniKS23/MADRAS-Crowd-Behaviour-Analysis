
from pathlib import Path
import pandas as pd
import numpy as np

from shapely import wkt
from shapely.geometry import Point, MultiPoint

DATA_DIR = Path(r"D:\CV\Data_Madras")

TRAJECTORY_FILE = Path(
    r"D:\CV\results\movement_analysis\analysis_ready_1A.csv"
)

GEOMETRY_FILE = DATA_DIR / "Geometry.csv"

OUTPUT_DIR = Path(r"D:\CV\results\spatial_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "obstacle_proximity_1A.csv"

# Verified local-to-RGF transformation.
a = 0.985976219
b = -0.166869696
d = 0.166870879
e = 0.985982553
x_offset = 842502.290005
y_offset = 6520336.659989

print("Loading trajectory observations...")

df = pd.read_csv(TRAJECTORY_FILE)

valid = df[
    df["valid_smoothed_position"].astype(bool)
].copy()

x = valid["smooth_x"].to_numpy()
y = valid["smooth_y"].to_numpy()

global_x = a * x + b * y + x_offset
global_y = d * x + e * y + y_offset

pedestrian_points = MultiPoint(
    list(zip(global_x, global_y))
)

pedestrian_hull = pedestrian_points.convex_hull

print("Valid observations:", len(valid))
print("Pedestrian hull area:", pedestrian_hull.area, "m²")

print("\nLoading geometry...")

geometry_df = pd.read_csv(GEOMETRY_FILE)

results = []

for index, row in geometry_df.iterrows():

    category = str(row["Type"])

    try:
        geom = wkt.loads(row["WKT"])
    except Exception as error:
        print(f"Skipping geometry {index}: {error}")
        continue

    # Distance from geometry to all observed positions.
    nearest_observation_distance = geom.distance(
        pedestrian_points
    )

    # Intersection with the overall trajectory convex hull.
    hull_intersection = geom.intersects(
        pedestrian_hull
    )

    intersection_area = geom.intersection(
        pedestrian_hull
    ).area

    results.append({
        "geometry_index": index,
        "type": category,
        "distance_to_observed_position_m":
            nearest_observation_distance,
        "intersects_trajectory_hull":
            hull_intersection,
        "intersection_area_m2":
            intersection_area,
        "geometry_area_m2": geom.area
    })

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    "distance_to_observed_position_m"
)

result_df.to_csv(OUTPUT_CSV, index=False)

print("\n========== OBSTACLE PROXIMITY SUMMARY ==========")

print("\nClosest 20 geometry features:")
print(
    result_df[
        [
            "geometry_index",
            "type",
            "distance_to_observed_position_m",
            "intersects_trajectory_hull",
            "intersection_area_m2"
        ]
    ].head(20).to_string(index=False)
)

print("\n========== DISTANCE COUNTS ==========")

for threshold in [0, 0.5, 1, 2, 5]:
    count = (
        result_df["distance_to_observed_position_m"]
        <= threshold
    ).sum()

    print(
        f"Features within {threshold} m: {count}"
    )

print("\n========== TYPE SUMMARY ==========")

summary = (
    result_df.groupby("type")
    .agg(
        total_features=("type", "count"),
        intersecting_hull=(
            "intersects_trajectory_hull", "sum"
        ),
        nearest_distance_m=(
            "distance_to_observed_position_m", "min"
        )
    )
    .sort_values("nearest_distance_m")
)

print(summary.to_string())

print("\nSaved:", OUTPUT_CSV)
print("Obstacle proximity analysis completed.")
