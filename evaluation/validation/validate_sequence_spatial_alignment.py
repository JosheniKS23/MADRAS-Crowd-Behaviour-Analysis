from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from shapely import wkt
from shapely.ops import transform as shapely_transform
from shapely.geometry import (
    Polygon, MultiPolygon, LineString, LinearRing,
    MultiLineString, GeometryCollection
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\CV")
DATA_DIR = ROOT / "Data_Madras" / "TopView_trajectories"
GEOMETRY_FILE = ROOT / "Data_Madras" / "Geometry.csv"

INSPECTION_DIR = ROOT / "results" / "sequence_inspection"
TRANSFORM_FILE = INSPECTION_DIR / "coordinate_transform_comparison.csv"

OUTPUT_DIR = ROOT / "results" / "sequence_spatial_validation"

REFERENCE_SEQUENCE = "TopView_1A"
MAX_PLOT_POINTS = 30000
FPS = 30.0


# ============================================================
# GEOMETRY HELPERS
# ============================================================

def load_environment_geometry():
    geometry_df = pd.read_csv(GEOMETRY_FILE)

    required = {"Type", "WKT"}
    if not required.issubset(geometry_df.columns):
        raise ValueError(
            f"Geometry.csv must contain columns {required}. "
            f"Found: {list(geometry_df.columns)}"
        )

    geometries = []
    errors = []

    for index, row in geometry_df.iterrows():
        try:
            geom = wkt.loads(str(row["WKT"]))
            if not geom.is_empty:
                geometries.append({
                    "type": str(row["Type"]),
                    "geometry": geom,
                    "source_row": int(index)
                })
        except Exception as exc:
            errors.append({
                "source_row": int(index),
                "type": str(row["Type"]),
                "error": repr(exc)
            })

    return geometries, errors


def iter_lines(geom):
    """Yield line-like coordinate sequences from Shapely geometries."""
    if geom is None or geom.is_empty:
        return

    if isinstance(geom, Polygon):
        yield geom.exterior
        for ring in geom.interiors:
            yield ring

    elif isinstance(geom, (LineString, LinearRing)):
        yield geom

    elif isinstance(geom, (MultiPolygon, MultiLineString, GeometryCollection)):
        for part in geom.geoms:
            yield from iter_lines(part)


def make_rgf_to_reference_transform(reference_row):
    """
    Construct RGF -> TopView_1A local coordinate transformation.

    RGF = intercept + A * [x, y]
    [x_ref, y_ref] = inverse(A_ref) * (RGF - intercept_ref)
    """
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


def transform_geometry_to_reference(geom, transform_function):
    return shapely_transform(transform_function, geom)


# ============================================================
# LOAD TRANSFORM PARAMETERS
# ============================================================

def load_transforms():
    transforms = pd.read_csv(TRANSFORM_FILE)

    required = {
        "sequence",
        "X_intercept", "X_x_coefficient", "X_y_coefficient",
        "Y_intercept", "Y_x_coefficient", "Y_y_coefficient",
        "residual_p95_m"
    }

    if not required.issubset(transforms.columns):
        raise ValueError(
            f"Transform file is missing columns: "
            f"{required - set(transforms.columns)}"
        )

    return transforms.set_index("sequence")


# ============================================================
# LOAD TRAJECTORIES
# ============================================================

COLUMNS = [
    "id", "frame", "x", "y", "z",
    "id_global", "time_s", "x_RGF", "y_RGF"
]


def load_sequence(path):
    df = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=COLUMNS,
        engine="python"
    )

    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["frame", "x", "y", "x_RGF", "y_RGF"]
    ).copy()

    return df


# ============================================================
# SPATIAL VALIDATION
# ============================================================

def analyse_sequence(path, transform_row, reference_transform,
                     environment_reference, geometry_bounds):
    sequence = path.stem

    print(f"Validating {sequence} ...")

    df = load_sequence(path)

    # Apply this sequence's own fitted transformation.
    predicted_X = (
        transform_row["X_intercept"]
        + transform_row["X_x_coefficient"] * df["x"]
        + transform_row["X_y_coefficient"] * df["y"]
    )

    predicted_Y = (
        transform_row["Y_intercept"]
        + transform_row["Y_x_coefficient"] * df["x"]
        + transform_row["Y_y_coefficient"] * df["y"]
    )

    residual = np.sqrt(
        (predicted_X - df["x_RGF"]) ** 2
        + (predicted_Y - df["y_RGF"]) ** 2
    )

    # Use the provided RGF coordinates for the common map.
    to_reference = make_rgf_to_reference_transform(
        reference_transform
    )

    x_ref, y_ref = to_reference(
        df["x_RGF"].to_numpy(),
        df["y_RGF"].to_numpy()
    )

    df["x_reference"] = x_ref
    df["y_reference"] = y_ref

    # Environment bounds in RGF coordinates.
    minx, miny, maxx, maxy = geometry_bounds

    # Fraction of observations within environment bounds plus margin.
    margin = 5.0

    within_bounds = (
        df["x_RGF"].between(minx - margin, maxx + margin)
        & df["y_RGF"].between(miny - margin, maxy + margin)
    )

    # Coordinate ranges in the shared TopView_1A reference frame.
    result = {
        "sequence": sequence,
        "observations": len(df),
        "unique_pedestrians": int(df["id_global"].nunique()),
        "frames": int(df["frame"].nunique()),

        "local_x_min": float(df["x"].min()),
        "local_x_max": float(df["x"].max()),
        "local_y_min": float(df["y"].min()),
        "local_y_max": float(df["y"].max()),

        "rgf_X_min": float(df["x_RGF"].min()),
        "rgf_X_max": float(df["x_RGF"].max()),
        "rgf_Y_min": float(df["y_RGF"].min()),
        "rgf_Y_max": float(df["y_RGF"].max()),

        "reference_x_min": float(df["x_reference"].min()),
        "reference_x_max": float(df["x_reference"].max()),
        "reference_y_min": float(df["y_reference"].min()),
        "reference_y_max": float(df["y_reference"].max()),

        "transform_residual_mean_m": float(residual.mean()),
        "transform_residual_median_m": float(residual.median()),
        "transform_residual_p95_m": float(residual.quantile(0.95)),
        "transform_residual_max_m": float(residual.max()),

        "observations_within_geometry_bounds_5m": float(
            within_bounds.mean()
        ),

        "reference_transform_residual_p95_m": float(
            reference_transform["residual_p95_m"]
        )
    }

    # Plot a deterministic sample of trajectory points.
    if len(df) > MAX_PLOT_POINTS:
        plot_df = df.sample(
            n=MAX_PLOT_POINTS,
            random_state=42
        )
    else:
        plot_df = df

    fig, ax = plt.subplots(figsize=(12, 8))

    # Plot environment outlines in the TopView_1A reference frame.
    for item in environment_reference:
        geom = item["geometry"]

        for line in iter_lines(geom):
            coords = np.asarray(line.coords)
            ax.plot(
                coords[:, 0],
                coords[:, 1],
                color="black",
                linewidth=0.8,
                alpha=0.75
            )

    ax.scatter(
        plot_df["x_reference"],
        plot_df["y_reference"],
        s=1,
        alpha=0.25,
        label="Pedestrian observations"
    )

    ax.set_title(
        f"{sequence}: pedestrian positions and MADRAS geometry\n"
        "Coordinates transformed into TopView_1A reference frame"
    )
    ax.set_xlabel("Reference X (m)")
    ax.set_ylabel("Reference Y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)
    ax.legend(markerscale=5)

    fig.tight_layout()

    plot_path = OUTPUT_DIR / f"{sequence}_spatial_overlay.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    result["overlay_file"] = str(plot_path)

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("SEQUENCE SPATIAL ALIGNMENT VALIDATION")
    print("=" * 72)

    transforms = load_transforms()

    if REFERENCE_SEQUENCE not in transforms.index:
        raise ValueError(
            f"{REFERENCE_SEQUENCE} transformation not found."
        )

    reference_transform = transforms.loc[REFERENCE_SEQUENCE]

    geometries, geometry_errors = load_environment_geometry()

    if not geometries:
        raise ValueError("No valid geometries found in Geometry.csv.")

    # Transform all environment geometries into the reference frame.
    to_reference = make_rgf_to_reference_transform(
        reference_transform
    )

    environment_reference = []

    for item in geometries:
        environment_reference.append({
            "type": item["type"],
            "geometry": transform_geometry_to_reference(
                item["geometry"],
                to_reference
            )
        })

    # Combined environment bounds in original RGF coordinates.
    all_bounds = np.array([
        item["geometry"].bounds for item in geometries
    ])

    geometry_bounds = (
        float(all_bounds[:, 0].min()),
        float(all_bounds[:, 1].min()),
        float(all_bounds[:, 2].max()),
        float(all_bounds[:, 3].max())
    )

    print(f"Valid geometries: {len(geometries)}")
    print(f"Geometry parsing errors: {len(geometry_errors)}")
    print(f"Environment RGF bounds: {geometry_bounds}\n")

    files = sorted(DATA_DIR.glob("TopView_*.txt"))

    results = []

    for path in files:
        sequence = path.stem

        if sequence not in transforms.index:
            print(f"Skipping {sequence}: no fitted transformation.")
            continue

        result = analyse_sequence(
            path,
            transforms.loc[sequence],
            reference_transform,
            environment_reference,
            geometry_bounds
        )

        results.append(result)

    # Save summary.
    summary = pd.DataFrame(results)

    summary_path = OUTPUT_DIR / "spatial_alignment_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Save geometry parsing errors.
    errors_path = OUTPUT_DIR / "geometry_parsing_errors.csv"
    pd.DataFrame(geometry_errors).to_csv(
        errors_path,
        index=False
    )

    # Save a text report.
    report_path = OUTPUT_DIR / "spatial_alignment_report.txt"

    with report_path.open("w", encoding="utf-8") as f:
        f.write("SEQUENCE SPATIAL ALIGNMENT REPORT\n")
        f.write("=" * 72 + "\n\n")

        f.write(f"Sequences analysed: {len(results)}\n")
        f.write(f"Valid geometries: {len(geometries)}\n")
        f.write(f"Geometry parsing errors: {len(geometry_errors)}\n")
        f.write(f"Reference sequence: {REFERENCE_SEQUENCE}\n")
        f.write(
            "All pedestrian coordinates were mapped through their "
            "sequence-specific affine transformations into RGF, then "
            "converted into the TopView_1A local reference frame.\n\n"
        )

        f.write(summary.to_string(index=False))
        f.write("\n\nINTERPRETATION\n")
        f.write("-" * 72 + "\n")
        f.write(
            "1. Low affine residuals indicate that the fitted transformation "
            "reproduces the supplied RGF coordinates accurately.\n"
        )
        f.write(
            "2. The geometry-bound percentage is a broad spatial coverage "
            "check, not proof that every pedestrian lies inside the "
            "recorded camera's visible area.\n"
        )
        f.write(
            "3. Visual overlays must be inspected for systematic shifts, "
            "rotation errors, or unexpected spatial coverage.\n"
        )
        f.write(
            "4. Conversion to the TopView_1A reference frame makes spatial "
            "grids comparable only if the RGF coordinates and environment "
            "geometry are correctly registered.\n"
        )

    print("\n" + "=" * 72)
    print("SPATIAL VALIDATION SUMMARY")
    print("=" * 72)

    print(
        summary[
            [
                "sequence",
                "observations",
                "transform_residual_p95_m",
                "observations_within_geometry_bounds_5m",
                "reference_x_min",
                "reference_x_max",
                "reference_y_min",
                "reference_y_max"
            ]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(summary_path)
    print(report_path)
    print(errors_path)
    print(f"\nIndividual overlays: {OUTPUT_DIR}")

    print("\nSpatial validation complete. No features were extracted.")


if __name__ == "__main__":
    main()
