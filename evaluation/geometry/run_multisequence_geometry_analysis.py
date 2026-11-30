
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from shapely import wkt, force_2d
from shapely.geometry import Point, box, Polygon, MultiPolygon
from shapely.ops import transform as shapely_transform, unary_union


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\CV")

GEOMETRY_FILE = ROOT / "Data_Madras" / "Geometry.csv"

TRANSFORM_FILE = (
    ROOT / "results" / "sequence_inspection"
    / "coordinate_transform_comparison.csv"
)

REFERENCE_SEQUENCE = "TopView_1A"

INPUT_FILE = (
    ROOT / "results" / "research_extensions"
    / "instability_index.csv"
)

OUT = ROOT / "results" / "geometry_behaviour_analysis"
OUT.mkdir(parents=True, exist_ok=True)

CELL_SIZE = 1.0

DISTANCE_BINS = [-1e-9, 1, 2, 3, np.inf]
DISTANCE_LABELS = ["0-1m", "1-2m", "2-3m", ">3m"]


# ============================================================
# COORDINATE TRANSFORMATION
# ============================================================

def make_rgf_to_reference_transform(reference_row):

    A = np.array([
        [
            reference_row["X_x_coefficient"],
            reference_row["X_y_coefficient"]
        ],
        [
            reference_row["Y_x_coefficient"],
            reference_row["Y_y_coefficient"]
        ]
    ], dtype=float)

    intercept = np.array([
        reference_row["X_intercept"],
        reference_row["Y_intercept"]
    ], dtype=float)

    inverse_A = np.linalg.inv(A)

    def transform_xy(x, y, z=None):

        x_arr = np.asarray(x)
        y_arr = np.asarray(y)

        points = np.stack([
            x_arr - intercept[0],
            y_arr - intercept[1]
        ], axis=0)

        converted = inverse_A @ points

        if z is None:
            return converted[0], converted[1]

        return converted[0], converted[1], z

    return transform_xy


# ============================================================
# GEOMETRY LOADING
# ============================================================

def load_geometry():

    geometry_df = pd.read_csv(GEOMETRY_FILE)

    transforms = pd.read_csv(TRANSFORM_FILE)
    transforms = transforms.set_index("sequence")

    if REFERENCE_SEQUENCE not in transforms.index:
        raise ValueError("Reference transformation not found.")

    reference_row = transforms.loc[REFERENCE_SEQUENCE]

    to_reference = make_rgf_to_reference_transform(
        reference_row
    )

    geometries = []
    errors = []

    for index, row in geometry_df.iterrows():

        try:
            geom = wkt.loads(str(row["WKT"]))
            geom = force_2d(geom)

            if geom.is_empty:
                continue

            geom = shapely_transform(to_reference, geom)

            geometries.append({
                "geometry_index": int(index),
                "category": str(row["Type"]),
                "geometry": geom
            })

        except Exception as exc:

            errors.append({
                "geometry_index": int(index),
                "category": str(row["Type"]),
                "error": repr(exc)
            })

    return geometries, errors


# ============================================================
# DISTANCE HELPERS
# ============================================================

def safe_category_name(category):

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        category.lower()
    ).strip("_")


def iter_polygon_rings(geom):

    if geom is None or geom.is_empty:
        return

    if isinstance(geom, Polygon):

        yield geom.exterior

        for ring in geom.interiors:
            yield ring

    elif isinstance(geom, MultiPolygon):

        for part in geom.geoms:
            yield from iter_polygon_rings(part)

    elif hasattr(geom, "geoms"):

        for part in geom.geoms:
            yield from iter_polygon_rings(part)


def calculate_cell_geometry_distances(behaviour, geometries):

    cells = (
        behaviour[
            [
                "grid_x", "grid_y",
                "cell_x_center", "cell_y_center"
            ]
        ]
        .drop_duplicates()
        .sort_values(["grid_y", "grid_x"])
        .reset_index(drop=True)
    )

    if cells.duplicated(["grid_x", "grid_y"]).any():
        raise ValueError("Inconsistent grid-cell centre coordinates.")

    category_groups = {}

    for item in geometries:
        category_groups.setdefault(
            item["category"], []
        ).append(item["geometry"])

    category_unions = {
        category: unary_union(items)
        for category, items in category_groups.items()
    }

    all_union = unary_union([
        item["geometry"] for item in geometries
    ])

    rows = []
    half = CELL_SIZE / 2

    for _, cell in cells.iterrows():

        cx = float(cell["cell_x_center"])
        cy = float(cell["cell_y_center"])

        cell_polygon = box(
            cx - half,
            cy - half,
            cx + half,
            cy + half
        )

        center_point = Point(cx, cy)

        row = {
            "grid_x": int(cell["grid_x"]),
            "grid_y": int(cell["grid_y"]),
            "cell_x_center": cx,
            "cell_y_center": cy,

            "distance_to_all_geometry_cell_m":
                cell_polygon.distance(all_union),

            "distance_to_all_geometry_center_m":
                center_point.distance(all_union)
        }

        category_distances = {}

        for category, category_union in category_unions.items():

            distance = cell_polygon.distance(category_union)

            key = (
                "distance_to_"
                + safe_category_name(category)
                + "_m"
            )

            row[key] = distance
            category_distances[category] = distance

        nearest_category = min(
            category_distances,
            key=category_distances.get
        )

        row["nearest_geometry_category"] = nearest_category

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# BEHAVIOUR AGGREGATION
# ============================================================

def aggregate_test_behaviour():

    df = pd.read_csv(INPUT_FILE)

    required = {
        "sequence_id",
        "frame",
        "grid_x",
        "grid_y",
        "cell_x_center",
        "cell_y_center",
        "split",
        "state_code",
        "instability_index",
        "pedestrian_count"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("\nInput observations:", len(df))

    df = df[df["split"] == "test"].copy()

    print("Test observations:", len(df))
    print("Sequences:", df["sequence_id"].nunique())

    keys = [
        "sequence_id",
        "frame",
        "grid_x",
        "grid_y"
    ]

    if df.duplicated(keys).any():
        raise ValueError(
            "Duplicate sequence-frame-grid observations found."
        )

    cell_summary = (
        df.groupby(
            ["sequence_id", "grid_x", "grid_y"],
            as_index=False
        )
        .agg(
            cell_x_center=("cell_x_center", "first"),
            cell_y_center=("cell_y_center", "first"),
            observations=("state_code", "size"),
            slower_state_fraction=("state_code", "mean"),
            mean_instability=("instability_index", "mean"),
            mean_pedestrian_count=("pedestrian_count", "mean")
        )
    )

    centre_check = (
        df.groupby(["grid_x", "grid_y"])
        .agg(
            x_unique=("cell_x_center", "nunique"),
            y_unique=("cell_y_center", "nunique")
        )
    )

    if (
        (centre_check["x_unique"] > 1).any()
        or (centre_check["y_unique"] > 1).any()
    ):
        raise ValueError(
            "Grid-cell centres are inconsistent across observations."
        )

    return cell_summary


# ============================================================
# DISTANCE BANDS AND CATEGORY ANALYSIS
# ============================================================

def create_long_distance_table(merged):

    distance_columns = [
        col for col in merged.columns
        if col.startswith("distance_to_")
        and col.endswith("_m")
        and col != "distance_to_all_geometry_center_m"
    ]

    long_frames = []

    for col in distance_columns:

        if col == "distance_to_all_geometry_cell_m":
            category = "All geometry"
        else:
            category = col[
                len("distance_to_"):-len("_m")
            ].replace("_", " ").title()

        temp = merged[
            [
                "sequence_id",
                "grid_x",
                "grid_y",
                "observations",
                "slower_state_fraction",
                "mean_instability",
                "mean_pedestrian_count",
                col
            ]
        ].copy()

        temp = temp.rename(
            columns={col: "distance_m"}
        )

        temp["geometry_category"] = category

        temp["distance_band"] = pd.cut(
            temp["distance_m"],
            bins=DISTANCE_BINS,
            labels=DISTANCE_LABELS,
            include_lowest=True
        )

        long_frames.append(temp)

    return pd.concat(long_frames, ignore_index=True)


def make_summaries(long_df):

    overall = (
        long_df.groupby(
            ["geometry_category", "distance_band"],
            observed=False
        )
        .agg(
            sequence_cell_count=("sequence_id", "size"),
            unique_grid_cells=("grid_x", "nunique"),
            sequence_count=("sequence_id", "nunique"),
            mean_slower_state_fraction=(
                "slower_state_fraction", "mean"
            ),
            mean_instability=("mean_instability", "mean"),
            median_instability=("mean_instability", "median"),
            mean_observations_per_cell=("observations", "mean")
        )
        .reset_index()
    )

    by_sequence = (
        long_df.groupby(
            [
                "geometry_category",
                "sequence_id",
                "distance_band"
            ],
            observed=False
        )
        .agg(
            sequence_cell_count=("grid_x", "size"),
            mean_slower_state_fraction=(
                "slower_state_fraction", "mean"
            ),
            mean_instability=("mean_instability", "mean")
        )
        .reset_index()
    )

    return overall, by_sequence


# ============================================================
# SEQUENCE-LEVEL SPATIAL ASSOCIATIONS
# ============================================================

def calculate_spatial_correlations(merged):

    distance_columns = [
        col for col in merged.columns
        if col.startswith("distance_to_")
        and col.endswith("_m")
        and col != "distance_to_all_geometry_center_m"
    ]

    rows = []

    for sequence, group in merged.groupby("sequence_id"):

        for distance_col in distance_columns:

            for outcome in [
                "slower_state_fraction",
                "mean_instability"
            ]:

                valid = group[
                    [distance_col, outcome]
                ].dropna()

                if (
                    len(valid) < 5
                    or valid[distance_col].nunique() < 2
                    or valid[outcome].nunique() < 2
                ):
                    rho = np.nan
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        rho = spearmanr(
                            valid[distance_col],
                            valid[outcome]
                        ).statistic

                rows.append({
                    "sequence_id": sequence,
                    "geometry_measure": distance_col,
                    "behaviour_measure": outcome,
                    "number_of_cells": len(valid),
                    "spearman_rho": rho
                })

    return pd.DataFrame(rows)


# ============================================================
# VISUALISATION
# ============================================================

def create_geometry_map(merged, geometries):

    cell_map = (
        merged.groupby(
            [
                "grid_x", "grid_y",
                "cell_x_center", "cell_y_center"
            ],
            as_index=False
        )
        .agg(mean_instability=("mean_instability", "mean"))
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    scatter = ax.scatter(
        cell_map["cell_x_center"],
        cell_map["cell_y_center"],
        c=cell_map["mean_instability"],
        cmap="viridis",
        s=1050,
        marker="s",
        edgecolors="white",
        linewidths=0.7,
        alpha=0.9,
        vmin=0,
        vmax=1,
        zorder=1
    )

    for item in geometries:

        for ring in iter_polygon_rings(item["geometry"]):

            coords = np.asarray(ring.coords)

            ax.plot(
                coords[:, 0],
                coords[:, 1],
                color="black",
                linewidth=0.7,
                alpha=0.55,
                zorder=2
            )

    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Mean multidimensional instability index")

    ax.set_title(
        "MADRAS geometry and mean crowd instability\n"
        "Test-period observations across nine sequences"
    )

    ax.set_xlabel("TopView_1A reference X (m)")
    ax.set_ylabel("TopView_1A reference Y (m)")

    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    path = OUT / "geometry_instability_spatial_map.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)

    print("Saved:", path)


def create_distance_plot(overall):

    data = overall[
        overall["geometry_category"] == "All geometry"
    ].copy()

    data = data.dropna(
        subset=["mean_instability"]
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        data["distance_band"].astype(str),
        data["mean_instability"],
        marker="o",
        linewidth=2,
        label="Mean instability"
    )

    ax.set_xlabel("Distance from grid cell to nearest geometry")
    ax.set_ylabel("Mean instability index")

    ax.set_title(
        "Crowd instability across physical-geometry distance bands"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    path = OUT / "instability_by_geometry_distance.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)

    print("Saved:", path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("MULTI-SEQUENCE GEOMETRY–BEHAVIOUR ANALYSIS")
    print("=" * 75)

    print("\n[1/6] Loading and transforming geometry...")

    geometries, errors = load_geometry()

    print("Valid geometries:", len(geometries))
    print("Geometry parsing errors:", len(errors))

    if errors:
        pd.DataFrame(errors).to_csv(
            OUT / "geometry_parsing_errors.csv",
            index=False
        )

    print("\nGeometry categories:")

    category_counts = pd.Series(
        [item["category"] for item in geometries]
    ).value_counts()

    print(category_counts.to_string())

    print("\n[2/6] Loading test-period behaviour...")

    behaviour = aggregate_test_behaviour()

    print("\n[3/6] Calculating grid-cell geometry distances...")

    distances = calculate_cell_geometry_distances(
        behaviour,
        geometries
    )

    print("Grid cells:", len(distances))

    distances.to_csv(
        OUT / "geometry_cell_distances.csv",
        index=False
    )

    print("\n[4/6] Combining behaviour and geometry...")

    # Retain cell centres from behaviour.
    # Remove duplicate centre columns from distance data.
    distances_for_merge = distances.drop(
        columns=["cell_x_center", "cell_y_center"]
    )

    merged = behaviour.merge(
        distances_for_merge,
        on=["grid_x", "grid_y"],
        how="left",
        validate="many_to_one"
    )

    assert merged["cell_x_center"].notna().all()
    assert merged["cell_y_center"].notna().all()

    print(
        "Missing geometry distances:",
        merged["distance_to_all_geometry_cell_m"].isna().sum()
    )

    merged.to_csv(
        OUT / "geometry_behaviour_cell_summary.csv",
        index=False
    )

    print("Sequence-cell records:", len(merged))
    print("Sequences:", merged["sequence_id"].nunique())

    print("\n[5/6] Computing distance-band summaries...")

    long_df = create_long_distance_table(merged)

    overall, by_sequence = make_summaries(long_df)

    overall.to_csv(
        OUT / "geometry_distance_band_summary.csv",
        index=False
    )

    by_sequence.to_csv(
        OUT / "geometry_distance_band_by_sequence.csv",
        index=False
    )

    correlations = calculate_spatial_correlations(merged)

    correlations.to_csv(
        OUT / "geometry_sequence_correlations.csv",
        index=False
    )

    print("\n[6/6] Creating visualisations...")

    create_geometry_map(merged, geometries)
    create_distance_plot(overall)

    print("\n========== ALL-GEOMETRY DISTANCE SUMMARY ==========")

    print(
        overall[
            overall["geometry_category"] == "All geometry"
        ][
            [
                "distance_band",
                "sequence_cell_count",
                "sequence_count",
                "mean_slower_state_fraction",
                "mean_instability"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n========== SEQUENCE-LEVEL CORRELATIONS ==========")

    print(
        correlations[
            correlations["geometry_measure"]
            == "distance_to_all_geometry_cell_m"
        ].round(4).to_string(index=False)
    )

    print("\nOutputs saved to:", OUT)

    print("\nIMPORTANT:")
    print(
        "These are observational spatial associations. "
        "They do not establish obstacle causation or "
        "ground-truth bottleneck risk."
    )


if __name__ == "__main__":
    main()
