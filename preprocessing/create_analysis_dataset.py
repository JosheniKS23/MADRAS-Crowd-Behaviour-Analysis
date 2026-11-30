
from pathlib import Path
import pandas as pd
import numpy as np

INPUT_FILE = Path(
    r"D:\CV\results\movement_analysis\smoothed_movement_1A.csv"
)

OUTPUT_DIR = Path(
    r"D:\CV\results\movement_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# Sort observations chronologically within each pedestrian
df = df.sort_values(
    ["id", "frame"]
).reset_index(drop=True)

# Basic validity checks
df["valid_smoothed_position"] = (
    df["smooth_x"].notna() &
    df["smooth_y"].notna()
)

df["valid_smoothed_velocity"] = (
    df["smooth_speed"].notna() &
    df["smooth_heading"].notna()
)

# Flag suspicious measurements without deleting them
df["high_speed_flag"] = (
    df["smooth_speed"] > 2.5
)

df["high_acceleration_flag"] = (
    df["smooth_acceleration"] > 15
)

# Mark first and last observations of each pedestrian track
grouped = df.groupby("id")

df["track_start"] = (
    df["frame"] == grouped["frame"].transform("min")
)

df["track_end"] = (
    df["frame"] == grouped["frame"].transform("max")
)

# Track duration
track_info = (
    df.groupby("id")
    .agg(
        first_time=("t", "min"),
        last_time=("t", "max"),
        observations=("frame", "count")
    )
)

track_info["duration_seconds"] = (
    track_info["last_time"] -
    track_info["first_time"]
)

df["track_duration"] = (
    df["id"].map(track_info["duration_seconds"])
)

# Flag tracks shorter than 2 seconds
df["short_track_flag"] = (
    df["track_duration"] < 2.0
)

# A conservative quality indicator, not a ground-truth label
df["quality_flag"] = (
    df["valid_smoothed_velocity"] &
    ~df["high_speed_flag"] &
    ~df["high_acceleration_flag"] &
    ~df["short_track_flag"]
)

output_file = OUTPUT_DIR / "analysis_ready_1A.csv"

df.to_csv(output_file, index=False)

print("\n========== ANALYSIS DATASET SUMMARY ==========")

print("Total observations:", len(df))
print("Unique pedestrians:", df["id"].nunique())

print(
    "Valid smoothed positions:",
    df["valid_smoothed_position"].sum()
)

print(
    "Valid smoothed velocities:",
    df["valid_smoothed_velocity"].sum()
)

print(
    "High-speed observations:",
    df["high_speed_flag"].sum()
)

print(
    "High-acceleration observations:",
    df["high_acceleration_flag"].sum()
)

print(
    "Short-track observations:",
    df["short_track_flag"].sum()
)

print(
    "Quality-flagged observations:",
    df["quality_flag"].sum()
)

print("\nSaved:", output_file)
print("\nCompleted successfully.")
