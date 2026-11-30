from pathlib import Path
import argparse

import numpy as np
import pandas as pd


DATA_DIR = Path(r"D:\CV\Data_Madras\TopView_trajectories")
OUTPUT_ROOT = Path(r"D:\CV\results\multi_sequence")

COLUMNS = [
    "id", "frame", "x", "y", "z",
    "id_global", "t", "x_RGF", "y_RGF"
]

MAX_FRAME_GAP = 3


def process_sequence(sequence_name):

    input_file = DATA_DIR / f"{sequence_name}.txt"
    output_dir = OUTPUT_ROOT / sequence_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    print("\n" + "=" * 75)
    print("PROCESSING:", sequence_name)
    print("=" * 75)

    # --------------------------------------------------
    # LOAD
    # --------------------------------------------------

    df = pd.read_csv(
        input_file,
        sep=r"\s+",
        comment="#",
        header=None,
        names=COLUMNS
    )

    df = df.sort_values(
        ["id", "frame"]
    ).reset_index(drop=True)

    df["sequence_id"] = sequence_name

    print("Observations:", len(df))
    print("Pedestrians:", df["id"].nunique())
    print("Frames:", df["frame"].nunique())

    # --------------------------------------------------
    # TRACK QUALITY AND MOVEMENT
    # --------------------------------------------------

    duplicates = df.duplicated(
        subset=["id", "frame"]
    ).sum()

    grouped = df.groupby("id", sort=False)

    df["frame_gap"] = grouped["frame"].diff()
    df["time_gap"] = grouped["t"].diff()

    df["dx"] = grouped["x"].diff()
    df["dy"] = grouped["y"].diff()

    df["displacement"] = np.sqrt(
        df["dx"]**2 + df["dy"]**2
    )

    valid = (
        (df["time_gap"] > 0) &
        (df["frame_gap"] > 0) &
        (df["frame_gap"] <= MAX_FRAME_GAP)
    )

    df["valid_interval"] = valid

    df["speed"] = np.nan
    df.loc[valid, "speed"] = (
        df.loc[valid, "displacement"] /
        df.loc[valid, "time_gap"]
    )

    df["heading"] = np.nan
    df.loc[valid, "heading"] = np.arctan2(
        df.loc[valid, "dy"],
        df.loc[valid, "dx"]
    )

    valid_speeds = df.loc[valid, "speed"]

    speed_99 = (
        valid_speeds.quantile(0.99)
        if len(valid_speeds) else np.nan
    )

    df["possible_speed_outlier"] = (
        df["speed"] > speed_99
    )

    # --------------------------------------------------
    # TRACK SUMMARY
    # --------------------------------------------------

    track_summary = df.groupby("id").agg(
        observations=("frame", "count"),
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        first_time=("t", "min"),
        last_time=("t", "max"),
        valid_intervals=("valid_interval", "sum")
    ).reset_index()

    track_summary["duration_seconds"] = (
        track_summary["last_time"] -
        track_summary["first_time"]
    )

    track_summary.insert(
        0, "sequence_id", sequence_name
    )

    track_summary.to_csv(
        output_dir / "track_summary.csv",
        index=False
    )

    # --------------------------------------------------
    # ACCELERATION (SAME METHOD AS ORIGINAL SCRIPT)
    # --------------------------------------------------

    df["acceleration"] = np.nan

    for pedestrian_id, indices in df.groupby("id").groups.items():

        person = df.loc[indices]

        valid_indices = person.index[
            person["valid_interval"]
        ]

        current_time = df.loc[valid_indices, "t"]
        delta_time = current_time.diff()

        acceleration = (
            df.loc[valid_indices, "speed"].diff() /
            delta_time
        )

        df.loc[valid_indices, "acceleration"] = acceleration

    # --------------------------------------------------
    # SAVE
    # --------------------------------------------------

    output_file = output_dir / "movement_features.csv"

    df.to_csv(output_file, index=False)

    print("\n========== SUMMARY ==========")
    print("Duplicate ID-frame records:", duplicates)
    print("Valid movement intervals:", int(valid.sum()))
    print("99th percentile speed:", speed_99)
    print("Track summary saved.")
    print("Movement data saved:", output_file)

    print("\nSpeed statistics:")
    print(valid_speeds.describe())

    print("\nTrack duration statistics:")
    print(track_summary["duration_seconds"].describe())

    print("\nCompleted:", sequence_name)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sequence",
        required=True,
        help="For example: TopView_1B"
    )

    args = parser.parse_args()

    process_sequence(args.sequence)
