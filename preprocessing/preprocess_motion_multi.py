from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


OUTPUT_ROOT = Path(r"D:\CV\results\multi_sequence")

WINDOW_LENGTH = 7
POLYORDER = 2


def process_sequence(sequence_name):

    sequence_dir = OUTPUT_ROOT / sequence_name

    input_file = sequence_dir / "movement_features.csv"
    smoothed_file = sequence_dir / "smoothed_movement.csv"
    analysis_file = sequence_dir / "analysis_ready.csv"

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    print("\n" + "=" * 75)
    print("SMOOTHING AND QUALITY ANALYSIS:", sequence_name)
    print("=" * 75)

    df = pd.read_csv(input_file)

    # --------------------------------------------------
    # INITIALISE SMOOTHED FEATURES
    # --------------------------------------------------

    new_columns = [
        "smooth_x",
        "smooth_y",
        "smooth_vx",
        "smooth_vy",
        "smooth_speed",
        "smooth_heading",
        "smooth_acceleration",
        "smooth_tangential_acceleration",
    ]

    for column in new_columns:
        df[column] = np.nan

    processed_segments = 0
    skipped_segments = 0

    # --------------------------------------------------
    # SMOOTH EACH PEDESTRIAN TRACK
    # --------------------------------------------------

    for pedestrian_id, indices in df.groupby("id").groups.items():

        person = df.loc[indices].sort_values("frame")

        frame_gap = person["frame"].diff()
        time_gap = person["t"].diff()

        new_segment = (
            (frame_gap > 3) |
            (time_gap <= 0)
        )

        segment_ids = new_segment.cumsum()

        for _, segment in person.groupby(segment_ids):

            if len(segment) < WINDOW_LENGTH:
                skipped_segments += 1
                continue

            idx = segment.index

            x = segment["x"].to_numpy(dtype=float)
            y = segment["y"].to_numpy(dtype=float)
            t = segment["t"].to_numpy(dtype=float)

            # Guard against invalid numerical values.
            if not (
                np.isfinite(x).all() and
                np.isfinite(y).all() and
                np.isfinite(t).all()
            ):
                skipped_segments += 1
                continue

            if not np.all(np.diff(t) > 0):
                skipped_segments += 1
                continue

            smooth_x = savgol_filter(
                x,
                window_length=WINDOW_LENGTH,
                polyorder=POLYORDER,
                mode="interp"
            )

            smooth_y = savgol_filter(
                y,
                window_length=WINDOW_LENGTH,
                polyorder=POLYORDER,
                mode="interp"
            )

            vx = np.gradient(smooth_x, t)
            vy = np.gradient(smooth_y, t)

            speed = np.sqrt(vx**2 + vy**2)
            heading = np.arctan2(vy, vx)

            ax = np.gradient(vx, t)
            ay = np.gradient(vy, t)

            acceleration = np.sqrt(ax**2 + ay**2)

            tangential_acceleration = np.gradient(speed, t)

            df.loc[idx, "smooth_x"] = smooth_x
            df.loc[idx, "smooth_y"] = smooth_y
            df.loc[idx, "smooth_vx"] = vx
            df.loc[idx, "smooth_vy"] = vy
            df.loc[idx, "smooth_speed"] = speed
            df.loc[idx, "smooth_heading"] = heading
            df.loc[idx, "smooth_acceleration"] = acceleration
            df.loc[idx, "smooth_tangential_acceleration"] = (
                tangential_acceleration
            )

            processed_segments += 1

    # --------------------------------------------------
    # SAVE SMOOTHED DATA
    # --------------------------------------------------

    df.to_csv(smoothed_file, index=False)

    # --------------------------------------------------
    # ANALYSIS-READY QUALITY FLAGS
    # --------------------------------------------------

    df = df.sort_values(
        ["id", "frame"]
    ).reset_index(drop=True)

    df["valid_smoothed_position"] = (
        df["smooth_x"].notna() &
        df["smooth_y"].notna()
    )

    df["valid_smoothed_velocity"] = (
        df["smooth_speed"].notna() &
        df["smooth_heading"].notna()
    )

    df["high_speed_flag"] = (
        df["smooth_speed"] > 2.5
    )

    df["high_acceleration_flag"] = (
        df["smooth_acceleration"] > 15
    )

    grouped = df.groupby("id")

    df["track_start"] = (
        df["frame"] ==
        grouped["frame"].transform("min")
    )

    df["track_end"] = (
        df["frame"] ==
        grouped["frame"].transform("max")
    )

    track_info = df.groupby("id").agg(
        first_time=("t", "min"),
        last_time=("t", "max"),
        observations=("frame", "count")
    )

    track_info["duration_seconds"] = (
        track_info["last_time"] -
        track_info["first_time"]
    )

    df["track_duration"] = (
        df["id"].map(track_info["duration_seconds"])
    )

    df["short_track_flag"] = (
        df["track_duration"] < 2.0
    )

    df["quality_flag"] = (
        df["valid_smoothed_velocity"] &
        ~df["high_speed_flag"] &
        ~df["high_acceleration_flag"] &
        ~df["short_track_flag"]
    )

    df.to_csv(analysis_file, index=False)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n========== SMOOTHING SUMMARY ==========")

    print("Input observations:", len(df))
    print("Processed segments:", processed_segments)
    print("Skipped short/invalid segments:", skipped_segments)

    print(
        "Valid smoothed positions:",
        int(df["valid_smoothed_position"].sum())
    )

    print(
        "Valid smoothed velocities:",
        int(df["valid_smoothed_velocity"].sum())
    )

    print(
        "High-speed observations:",
        int(df["high_speed_flag"].sum())
    )

    print(
        "High-acceleration observations:",
        int(df["high_acceleration_flag"].sum())
    )

    print(
        "Short-track observations:",
        int(df["short_track_flag"].sum())
    )

    print(
        "Quality-flagged observations:",
        int(df["quality_flag"].sum())
    )

    print("\nSmoothed speed statistics:")
    print(
        df["smooth_speed"].dropna().describe(
            percentiles=[0.50, 0.95, 0.99]
        )
    )

    print("\nSaved:")
    print(smoothed_file)
    print(analysis_file)

    print("\nCompleted:", sequence_name)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sequence",
        required=True,
        help="Example: TopView_1B"
    )

    args = parser.parse_args()

    process_sequence(args.sequence)
