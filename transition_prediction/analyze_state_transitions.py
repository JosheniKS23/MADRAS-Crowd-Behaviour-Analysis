
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    r"D:\CV\results\behaviour_discovery\collective_behaviour_clusters_1A.csv"
)

OUTPUT_DIR = Path(r"D:\CV\results\transition_prediction")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTS_FILE = OUTPUT_DIR / "transition_counts_1A.csv"
PROB_FILE = OUTPUT_DIR / "transition_probabilities_1A.csv"
EVENTS_FILE = OUTPUT_DIR / "transition_events_1A.csv"
DWELL_FILE = OUTPUT_DIR / "state_durations_1A.csv"

FPS = 30.0

print("=" * 65)
print("TEMPORAL CROWD STATE-TRANSITION ANALYSIS")
print("=" * 65)

# ============================================================
# 1. LOAD CLUSTERED DATA
# ============================================================

print("\nLoading clustered regional observations...")

df = pd.read_csv(INPUT_FILE)

required = [
    "frame",
    "grid_x",
    "grid_y",
    "behaviour_cluster"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

df["frame"] = df["frame"].astype(int)
df["behaviour_cluster"] = (
    df["behaviour_cluster"].astype(int)
)

states = sorted(df["behaviour_cluster"].unique())

print("Observations:", len(df))
print("Behaviour states:", states)
print("Unique regions:", df[["grid_x", "grid_y"]].drop_duplicates().shape[0])
print("Frames:", df["frame"].nunique())

# ============================================================
# 2. FIND CONSECUTIVE-FRAME TRANSITIONS
# ============================================================

print("\nFinding consecutive-frame state transitions...")

df = df.sort_values(
    ["grid_x", "grid_y", "frame"]
).reset_index(drop=True)

grouped = df.groupby(
    ["grid_x", "grid_y"],
    sort=False
)

df["next_frame"] = grouped["frame"].shift(-1)
df["next_state"] = grouped["behaviour_cluster"].shift(-1)

df["frame_gap"] = df["next_frame"] - df["frame"]

# Only compare observations one frame apart.
consecutive = df[df["frame_gap"] == 1].copy()

consecutive["next_state"] = (
    consecutive["next_state"].astype(int)
)

consecutive["from_state"] = consecutive[
    "behaviour_cluster"
].astype(int)

consecutive["to_state"] = consecutive[
    "next_state"
].astype(int)

consecutive["transition_time_seconds"] = (
    consecutive["frame"] / FPS
)

# State changes only.
events = consecutive[
    consecutive["from_state"] != consecutive["to_state"]
].copy()

print("Consecutive-frame pairs:", len(consecutive))
print("Actual state transitions:", len(events))

if len(consecutive) == 0:
    raise ValueError(
        "No consecutive-frame observations found."
    )

# ============================================================
# 3. BUILD TRANSITION COUNT MATRIX
# ============================================================

counts = pd.crosstab(
    consecutive["from_state"],
    consecutive["to_state"]
)

counts = counts.reindex(
    index=states,
    columns=states,
    fill_value=0
)

print("\n========== TRANSITION COUNTS ==========")
print(counts)

counts.to_csv(COUNTS_FILE)

# ============================================================
# 4. CALCULATE TRANSITION PROBABILITIES
# ============================================================

# Row-normalized probabilities:
# P(next state | current state)

probabilities = counts.div(
    counts.sum(axis=1).replace(0, np.nan),
    axis=0
)

print("\n========== TRANSITION PROBABILITIES ==========")
print(probabilities.round(4))

probabilities.to_csv(PROB_FILE)

# ============================================================
# 5. TRANSITION EVENT SUMMARY
# ============================================================

print("\n========== STATE CHANGE SUMMARY ==========")

if len(events) > 0:

    event_summary = (
        events.groupby(["from_state", "to_state"])
        .size()
        .reset_index(name="transition_count")
    )

    event_summary["percentage_of_changes"] = (
        event_summary["transition_count"]
        / len(events) * 100
    )

    print(event_summary.to_string(index=False))

    events[
        [
            "grid_x",
            "grid_y",
            "frame",
            "transition_time_seconds",
            "from_state",
            "to_state"
        ]
    ].to_csv(EVENTS_FILE, index=False)

else:
    event_summary = pd.DataFrame()
    print("No state changes found.")

# ============================================================
# 6. CALCULATE STATE DURATIONS
# ============================================================

print("\nCalculating consecutive state durations...")

duration_records = []

for (gx, gy), group in df.groupby(
    ["grid_x", "grid_y"],
    sort=False
):

    group = group.sort_values("frame").reset_index(drop=True)

    frames = group["frame"].to_numpy()
    labels = group["behaviour_cluster"].to_numpy()

    if len(group) == 0:
        continue

    run_start = 0

    for i in range(1, len(group)):

        # A run ends when the frame sequence is broken
        # or when the assigned state changes.
        if (
            frames[i] != frames[i - 1] + 1
            or labels[i] != labels[i - 1]
        ):

            run_length = i - run_start
            state = int(labels[run_start])

            duration_records.append({
                "grid_x": gx,
                "grid_y": gy,
                "state": state,
                "duration_frames": run_length,
                "duration_seconds": run_length / FPS
            })

            run_start = i

    # Record final run.
    run_length = len(group) - run_start
    state = int(labels[run_start])

    duration_records.append({
        "grid_x": gx,
        "grid_y": gy,
        "state": state,
        "duration_frames": run_length,
        "duration_seconds": run_length / FPS
    })

durations = pd.DataFrame(duration_records)

print("\n========== STATE DURATION SUMMARY ==========")

duration_summary = (
    durations.groupby("state")["duration_seconds"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        minimum="min",
        maximum="max"
    )
)

print(duration_summary.round(3))

durations.to_csv(DWELL_FILE, index=False)

# ============================================================
# 7. TRANSITION COVERAGE
# ============================================================

print("\n========== TEMPORAL COVERAGE ==========")

print(
    "Consecutive-frame pair percentage:",
    round(len(consecutive) / len(df) * 100, 2),
    "%"
)

print(
    "State-change percentage among consecutive pairs:",
    round(len(events) / len(consecutive) * 100, 2),
    "%"
)

print(
    "Regions with at least one consecutive pair:",
    consecutive[["grid_x", "grid_y"]]
    .drop_duplicates().shape[0]
)

# ============================================================
# 8. SAVE FINAL RESULTS
# ============================================================

print("\n========== OUTPUT FILES ==========")

print("Transition counts:", COUNTS_FILE)
print("Transition probabilities:", PROB_FILE)
print("Transition events:", EVENTS_FILE)
print("State durations:", DWELL_FILE)

print("\nTemporal state-transition analysis completed.")
