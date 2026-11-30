
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"D:\CV\results\multi_sequence")
OUT = Path(r"D:\CV\results\multi_sequence_validation")
OUT.mkdir(parents=True, exist_ok=True)

SEQUENCES = [f"TopView_{x}" for x in
             ["1A", "1B", "1C", "2A", "2B", "2C", "2D", "2E", "2F"]]

FEATURES = [
    "pedestrian_count",
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_flow_coherence",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment",
]

regional_summaries = []
collective_summaries = []
all_regional = []
all_collective = []

print("=" * 90)
print("CROSS-SEQUENCE FEATURE INTEGRITY VALIDATION")
print("=" * 90)

for seq in SEQUENCES:
    folder = ROOT / seq
    regional_path = folder / "regional_features.csv"
    collective_path = folder / "collective_regional_features.csv"

    if not regional_path.exists() or not collective_path.exists():
        raise FileNotFoundError(f"Missing feature output for {seq}")

    regional = pd.read_csv(regional_path)
    collective = pd.read_csv(collective_path)

    all_regional.append(regional)
    all_collective.append(collective)

    # Check regional records
    required_keys = ["sequence_id", "frame", "grid_x", "grid_y"]
    missing_keys = [c for c in required_keys if c not in regional.columns]
    if missing_keys:
        raise ValueError(f"{seq}: missing regional key columns {missing_keys}")

    duplicate_keys = regional.duplicated(
        ["sequence_id", "frame", "grid_x", "grid_y"]
    ).sum()

    outside_grid = (
        ~regional["grid_x"].between(0, 9)
        | ~regional["grid_y"].between(0, 5)
    ).sum()

    invalid_counts = (
        regional["pedestrian_count"].isna()
        | (regional["pedestrian_count"] < 1)
    ).sum()

    missing_features = {
        c: regional[c].isna().mean() * 100
        for c in FEATURES if c in regional.columns
    }

    row = {
        "sequence_id": seq,
        "regional_rows": len(regional),
        "collective_rows": len(collective),
        "frames": regional["frame"].nunique(),
        "occupied_cells": regional[["grid_x", "grid_y"]].drop_duplicates().shape[0],
        "duplicate_region_frames": int(duplicate_keys),
        "outside_grid_records": int(outside_grid),
        "invalid_pedestrian_counts": int(invalid_counts),
        "min_pedestrians": regional["pedestrian_count"].min(),
        "max_pedestrians": regional["pedestrian_count"].max(),
        "collective_min_pedestrians": collective["pedestrian_count"].min(),
        "collective_invalid_records": int(
            (collective["pedestrian_count"] < 2).sum()
        ),
    }

    if "mean_time" in regional.columns:
        row["time_min_s"] = regional["mean_time"].min()
        row["time_max_s"] = regional["mean_time"].max()

    regional_summaries.append(row)

    # Feature distribution summary
    for feature in FEATURES:
        if feature not in regional.columns:
            continue

        values = regional[feature].dropna()

        regional_summaries[-1][f"{feature}_mean"] = (
            values.mean() if len(values) else np.nan
        )
        regional_summaries[-1][f"{feature}_median"] = (
            values.median() if len(values) else np.nan
        )

    collective_summaries.append({
        "sequence_id": seq,
        "rows": len(collective),
        "frames": collective["frame"].nunique(),
        "occupied_cells": collective[["grid_x", "grid_y"]]
                            .drop_duplicates().shape[0],
        "mean_pedestrian_count": collective["pedestrian_count"].mean(),
        "mean_speed": collective["mean_speed"].mean(),
        "mean_direction_disagreement":
            collective["regional_direction_disagreement"].mean(),
        "mean_flow_coherence":
            collective["regional_flow_coherence"].mean(),
    })

    print(
        f"{seq}: regional={len(regional):,}, "
        f"collective={len(collective):,}, "
        f"frames={regional['frame'].nunique():,}, "
        f"duplicate keys={duplicate_keys}, "
        f"outside grid={outside_grid}"
    )

# Save per-sequence reports
regional_report = pd.DataFrame(regional_summaries)
collective_report = pd.DataFrame(collective_summaries)

regional_report.to_csv(
    OUT / "regional_integrity_and_distribution.csv", index=False
)
collective_report.to_csv(
    OUT / "collective_sequence_summary.csv", index=False
)

# Combine only after retaining sequence IDs
combined_regional = pd.concat(all_regional, ignore_index=True)
combined_collective = pd.concat(all_collective, ignore_index=True)

combined_regional.to_csv(
    OUT / "all_regional_features.csv", index=False
)
combined_collective.to_csv(
    OUT / "all_collective_regional_features.csv", index=False
)

print("\n" + "=" * 90)
print("COMBINED DATASET")
print("=" * 90)
print(f"All regional records: {len(combined_regional):,}")
print(f"All collective records: {len(combined_collective):,}")
print(f"Sequences: {combined_regional['sequence_id'].nunique()}")
print(f"Unique sequence-frame pairs: "
      f"{combined_regional[['sequence_id', 'frame']].drop_duplicates().shape[0]:,}")

print("\nCollective feature summary:")
print(collective_report.to_string(index=False))

print(f"\nReports saved to: {OUT}")
print("Validation complete.")
