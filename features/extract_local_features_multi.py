from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(r"D:\CV")
OUTPUT_ROOT = ROOT / "results" / "multi_sequence"

RADIUS = 2.0
AREA = np.pi * RADIUS ** 2

# Each sequence's native coordinates -> EPSG:2154
# Values obtained from the independently validated transforms.
TRANSFORMS = {
    "TopView_1A": (
        [842502.2900037, 6520336.6599904],
        [[0.9859765364, -0.1668696345],
         [0.1668706025, 0.9859820617]]
    ),
    "TopView_1B": (
        [842502.2899767, 6520336.6599614],
        [[0.9873918069, -0.1582855395],
         [0.1582876560, 0.9873999671]]
    ),
    "TopView_1C": (
        [842502.2899947, 6520336.6600066],
        [[0.9873833741, -0.1583775226],
         [0.1583835709, 0.9873768646]]
    ),
    "TopView_2A": (
        [842502.2899931, 6520336.6600019],
        [[0.9829290970, -0.1839884396],
         [0.1839889846, 0.9829265993]]
    ),
    "TopView_2B": (
        [842502.2900026, 6520336.6600225],
        [[0.9829301918, -0.1839897349],
         [0.1839920376, 0.9829219451]]
    ),
    "TopView_2C": (
        [842502.2899974, 6520336.6600122],
        [[0.9873902932, -0.1582881677],
         [0.1582962842, 0.9873911612]]
    ),
    "TopView_2D": (
        [842502.2900280, 6520336.6599679],
        [[0.9859738445, -0.1668769586],
         [0.1668691453, 0.9859855324]]
    ),
    "TopView_2E": (
        [842502.2898948, 6520336.6599760],
        [[0.9859747496, -0.1668375138],
         [0.1668771286, 0.9859897894]]
    ),
    "TopView_2F": (
        [842502.2899077, 6520336.6600295],
        [[0.9873756364, -0.1582746331],
         [0.1582866913, 0.9873833821]]
    )
}

# TopView_1A is the common local-coordinate reference.
REF_B = np.array([842502.2900037, 6520336.6599904])
REF_A = np.array([
    [0.9859765364, -0.1668696345],
    [0.1668706025, 0.9859820617]
])


def transform_to_common_coordinates(df, sequence):
    if sequence not in TRANSFORMS:
        raise ValueError(f"No coordinate transform available for {sequence}")

    b, matrix = TRANSFORMS[sequence]
    b = np.asarray(b, dtype=float)
    matrix = np.asarray(matrix, dtype=float)

    native = df[["smooth_x", "smooth_y"]].to_numpy(dtype=float)

    # Native coordinates -> common EPSG:2154 coordinates.
    rgf = native @ matrix.T + b

    # EPSG:2154 -> TopView_1A local reference coordinates.
    common = np.linalg.solve(REF_A, (rgf - REF_B).T).T

    df["common_x"] = common[:, 0]
    df["common_y"] = common[:, 1]

    return df


def process_sequence(sequence):
    folder = OUTPUT_ROOT / sequence
    input_file = folder / "analysis_ready.csv"
    output_file = folder / "local_features.csv"

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    print("\n" + "=" * 75)
    print("LOCAL AND DIRECTIONAL FEATURE EXTRACTION:", sequence)
    print("=" * 75)

    df = pd.read_csv(input_file)

    valid = df[
        df["valid_smoothed_position"].fillna(False).astype(bool)
        & df["valid_smoothed_velocity"].fillna(False).astype(bool)
    ].copy()

    valid = valid.sort_values(["frame", "id"]).copy()

    print("Input observations:", len(df))
    print("Valid observations:", len(valid))

    # Add common spatial reference coordinates.
    valid = transform_to_common_coordinates(valid, sequence)

    # Initialize features.
    feature_columns = [
        "local_neighbour_count",
        "local_density",
        "local_mean_speed",
        "local_speed_std",
        "local_flow_coherence",
        "local_direction_disagreement",
        "focal_neighbour_alignment",
        "focal_neighbour_disagreement"
    ]

    for column in feature_columns:
        valid[column] = np.nan

    valid["local_neighbour_count"] = 0

    frame_groups = valid.groupby("frame", sort=True)
    total_frames = len(frame_groups)

    print("Neighbourhood radius:", RADIUS, "metres")
    print("Processing frames...")

    for frame_number, (frame, group) in enumerate(
        frame_groups, start=1
    ):
        indices = group.index.to_numpy()

        positions = group[
            ["smooth_x", "smooth_y"]
        ].to_numpy(dtype=float)

        speeds = group["smooth_speed"].to_numpy(dtype=float)
        headings = group["smooth_heading"].to_numpy(dtype=float)

        tree = cKDTree(positions)

        neighbour_lists = tree.query_ball_point(
            positions, r=RADIUS
        )

        n = len(group)

        counts = np.zeros(n, dtype=int)
        densities = np.zeros(n, dtype=float)
        mean_speeds = np.full(n, np.nan)
        speed_stds = np.full(n, np.nan)
        coherences = np.full(n, np.nan)
        disagreements = np.full(n, np.nan)
        alignments = np.full(n, np.nan)
        focal_disagreements = np.full(n, np.nan)

        for i, neighbours in enumerate(neighbour_lists):

            neighbours = [
                j for j in neighbours if j != i
            ]

            count = len(neighbours)
            counts[i] = count
            densities[i] = count / AREA

            if count == 0:
                continue

            neighbour_speeds = speeds[neighbours]
            neighbour_headings = headings[neighbours]

            mean_speeds[i] = np.mean(neighbour_speeds)
            speed_stds[i] = np.std(neighbour_speeds)

            # Neighbour-to-neighbour directional coherence.
            mean_x = np.mean(np.cos(neighbour_headings))
            mean_y = np.mean(np.sin(neighbour_headings))

            coherence = np.clip(
                np.sqrt(mean_x ** 2 + mean_y ** 2),
                0.0, 1.0
            )

            coherences[i] = coherence
            disagreements[i] = 1.0 - coherence

            # Focal pedestrian alignment with neighbours.
            alignment = np.mean(
                np.cos(headings[i] - neighbour_headings)
            )

            alignment = np.clip(alignment, -1.0, 1.0)

            alignments[i] = alignment
            focal_disagreements[i] = (1.0 - alignment) / 2.0

        values = {
            "local_neighbour_count": counts,
            "local_density": densities,
            "local_mean_speed": mean_speeds,
            "local_speed_std": speed_stds,
            "local_flow_coherence": coherences,
            "local_direction_disagreement": disagreements,
            "focal_neighbour_alignment": alignments,
            "focal_neighbour_disagreement": focal_disagreements
        }

        for column, array in values.items():
            valid.loc[indices, column] = array

        if frame_number % 500 == 0:
            print(f"Processed {frame_number}/{total_frames} frames")

    valid.to_csv(output_file, index=False)

    print("\n========== FEATURE SUMMARY ==========")
    print(valid[feature_columns].describe().round(4))

    print("\nMissing values:")
    print(valid[feature_columns].isna().sum())

    print("\nCommon coordinate bounds:")
    print(
        "X:", valid["common_x"].min(), "to",
        valid["common_x"].max()
    )
    print(
        "Y:", valid["common_y"].min(), "to",
        valid["common_y"].max()
    )

    print("\nOutput observations:", len(valid))
    print("Saved:", output_file)
    print("Completed:", sequence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True)
    args = parser.parse_args()

    process_sequence(args.sequence)
