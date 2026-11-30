from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(r"D:\CV")
OUTPUT_ROOT = ROOT / "results" / "multi_sequence"

GRID_ORIGIN_X = -6.0
GRID_ORIGIN_Y = 0.0
CELL_SIZE = 1.0
GRID_WIDTH = 10
GRID_HEIGHT = 6

# Native coordinates -> EPSG:2154.
TRANSFORMS = {
    "TopView_1A": ([842502.2900037, 6520336.6599904],
        [[0.9859765364, -0.1668696345],
         [0.1668706025, 0.9859820617]]),
    "TopView_1B": ([842502.2899767, 6520336.6599614],
        [[0.9873918069, -0.1582855395],
         [0.1582876560, 0.9873999671]]),
    "TopView_1C": ([842502.2899947, 6520336.6600066],
        [[0.9873833741, -0.1583775226],
         [0.1583835709, 0.9873768646]]),
    "TopView_2A": ([842502.2899931, 6520336.6600019],
        [[0.9829290970, -0.1839884396],
         [0.1839889846, 0.9829265993]]),
    "TopView_2B": ([842502.2900026, 6520336.6600225],
        [[0.9829301918, -0.1839897349],
         [0.1839920376, 0.9829219451]]),
    "TopView_2C": ([842502.2899974, 6520336.6600122],
        [[0.9873902932, -0.1582881677],
         [0.1582962842, 0.9873911612]]),
    "TopView_2D": ([842502.2900280, 6520336.6599679],
        [[0.9859738445, -0.1668769586],
         [0.1668691453, 0.9859855324]]),
    "TopView_2E": ([842502.2898948, 6520336.6599760],
        [[0.9859747496, -0.1668375138],
         [0.1668771286, 0.9859897894]]),
    "TopView_2F": ([842502.2899077, 6520336.6600295],
        [[0.9873756364, -0.1582746331],
         [0.1582866913, 0.9873833821]])
}

REF_A = np.array([
    [0.9859765364, -0.1668696345],
    [0.1668706025, 0.9859820617]
])


def process_sequence(sequence):

    folder = OUTPUT_ROOT / sequence
    input_file = folder / "local_features.csv"
    output_file = folder / "regional_features.csv"
    collective_file = folder / "collective_regional_features.csv"

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    if sequence not in TRANSFORMS:
        raise ValueError(f"Unknown sequence: {sequence}")

    print("\n" + "=" * 75)
    print("REGIONAL FEATURE EXTRACTION:", sequence)
    print("=" * 75)

    df = pd.read_csv(input_file)

    print("Input observations:", len(df))

    # Validate required columns.
    required = [
        "sequence_id", "id", "frame", "t",
        "smooth_speed", "smooth_heading",
        "local_density", "local_speed_std",
        "local_flow_coherence",
        "focal_neighbour_alignment",
        "common_x", "common_y"
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(subset=[
        "smooth_speed", "smooth_heading",
        "common_x", "common_y"
    ]).copy()

    # Apply the Jacobian of the coordinate transformation
    # to velocity vectors so all recordings share an orientation.
    _, native_matrix = TRANSFORMS[sequence]
    native_matrix = np.asarray(native_matrix, dtype=float)

    jacobian = np.linalg.solve(REF_A, native_matrix)

    native_vx = (
        df["smooth_speed"].to_numpy()
        * np.cos(df["smooth_heading"].to_numpy())
    )
    native_vy = (
        df["smooth_speed"].to_numpy()
        * np.sin(df["smooth_heading"].to_numpy())
    )

    native_velocity = np.column_stack([native_vx, native_vy])
    common_velocity = native_velocity @ jacobian.T

    df["velocity_x"] = common_velocity[:, 0]
    df["velocity_y"] = common_velocity[:, 1]

    velocity_magnitude = np.linalg.norm(common_velocity, axis=1)

    valid_direction = velocity_magnitude > 1e-10

    df["direction_x"] = np.nan
    df["direction_y"] = np.nan

    df.loc[valid_direction, "direction_x"] = (
        common_velocity[valid_direction, 0]
        / velocity_magnitude[valid_direction]
    )

    df.loc[valid_direction, "direction_y"] = (
        common_velocity[valid_direction, 1]
        / velocity_magnitude[valid_direction]
    )

    # Fixed common-coordinate grid.
    df["grid_x"] = np.floor(
        (df["common_x"] - GRID_ORIGIN_X) / CELL_SIZE
    ).astype(int)

    df["grid_y"] = np.floor(
        (df["common_y"] - GRID_ORIGIN_Y) / CELL_SIZE
    ).astype(int)

    outside = (
        (df["grid_x"] < 0) |
        (df["grid_x"] >= GRID_WIDTH) |
        (df["grid_y"] < 0) |
        (df["grid_y"] >= GRID_HEIGHT)
    )

    print("Observations outside grid:", int(outside.sum()))

    df = df.loc[~outside].copy()

    # Aggregate by recording, frame and spatial cell.
    group_columns = [
        "sequence_id", "frame", "grid_x", "grid_y"
    ]

    grouped = df.groupby(group_columns, sort=True)

    regional = grouped.agg(
        pedestrian_count=("id", "nunique"),

        mean_time=("t", "mean"),

        mean_speed=("smooth_speed", "mean"),
        speed_std=("smooth_speed", "std"),
        maximum_speed=("smooth_speed", "max"),

        mean_velocity_x=("velocity_x", "mean"),
        mean_velocity_y=("velocity_y", "mean"),

        mean_direction_x=("direction_x", "mean"),
        mean_direction_y=("direction_y", "mean"),

        mean_local_density=("local_density", "mean"),
        mean_local_speed_variation=("local_speed_std", "mean"),
        mean_local_flow_coherence=("local_flow_coherence", "mean"),
        mean_focal_alignment=("focal_neighbour_alignment", "mean")

    ).reset_index()

    # Derived regional measurements.
    regional["regional_density"] = (
        regional["pedestrian_count"] / CELL_SIZE**2
    )

    regional["regional_mean_flow_speed"] = np.sqrt(
        regional["mean_velocity_x"]**2
        + regional["mean_velocity_y"]**2
    )

    regional["regional_flow_coherence"] = np.sqrt(
        regional["mean_direction_x"]**2
        + regional["mean_direction_y"]**2
    ).clip(0, 1)

    regional["regional_direction_disagreement"] = (
        1 - regional["regional_flow_coherence"]
    )

    regional["regional_flow_direction"] = np.arctan2(
        regional["mean_velocity_y"],
        regional["mean_velocity_x"]
    )

    regional["cell_x_center"] = (
        GRID_ORIGIN_X +
        (regional["grid_x"] + 0.5) * CELL_SIZE
    )

    regional["cell_y_center"] = (
        GRID_ORIGIN_Y +
        (regional["grid_y"] + 0.5) * CELL_SIZE
    )

    regional = regional.sort_values(
        ["frame", "grid_x", "grid_y"]
    ).reset_index(drop=True)

    # Preserve all occupied cells.
    regional.to_csv(output_file, index=False)

    # Separate collective observations for behaviour discovery.
    collective = regional[
        regional["pedestrian_count"] >= 2
    ].copy()

    collective.to_csv(collective_file, index=False)

    summary_columns = [
        "pedestrian_count",
        "regional_density",
        "mean_speed",
        "speed_std",
        "maximum_speed",
        "regional_mean_flow_speed",
        "regional_flow_coherence",
        "regional_direction_disagreement",
        "mean_local_density",
        "mean_local_speed_variation",
        "mean_local_flow_coherence",
        "mean_focal_alignment"
    ]

    print("\n========== REGIONAL FEATURE SUMMARY ==========")
    print(regional[summary_columns].describe().round(4))

    print("\nMissing values:")
    print(regional[summary_columns].isna().sum())

    print("\n========== SPATIAL SUMMARY ==========")
    print("Regional records:", len(regional))
    print("Frames:", regional["frame"].nunique())
    print("Occupied cells:", regional.groupby(
        ["grid_x", "grid_y"]
    ).ngroups)
    print("Maximum pedestrians per cell:", regional["pedestrian_count"].max())

    print("\n========== COLLECTIVE DATASET ==========")
    print("Records with >= 2 pedestrians:", len(collective))
    print("Collective fraction:", round(
        len(collective) / len(regional), 4
    ))

    print("\nSaved:")
    print(output_file)
    print(collective_file)
    print("\nCompleted:", sequence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True)
    args = parser.parse_args()

    process_sequence(args.sequence)
