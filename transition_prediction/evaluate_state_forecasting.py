
from pathlib import Path

import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    r"D:\CV\results\behaviour_discovery\collective_behaviour_clusters_1A.csv"
)

OUTPUT_DIR = Path(r"D:\CV\results\transition_prediction")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_FILE = OUTPUT_DIR / "forecasting_metrics_1A.csv"
DETAILS_FILE = OUTPUT_DIR / "forecasting_predictions_1A.csv"

FPS = 30.0
TRAIN_RATIO = 0.70

# Prediction horizons in frames.
HORIZONS = [1, 5, 15, 30]

print("=" * 70)
print("TEMPORAL CROWD STATE FORECASTING")
print("=" * 70)

# ============================================================
# 1. LOAD AND PREPARE DATA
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

df = df.sort_values(
    ["grid_x", "grid_y", "frame"]
).reset_index(drop=True)

states = sorted(df["behaviour_cluster"].unique())

print("Observations:", len(df))
print("States:", states)

# ============================================================
# 2. CHRONOLOGICAL TRAIN-TEST SPLIT
# ============================================================

min_frame = df["frame"].min()
max_frame = df["frame"].max()

split_frame = int(
    min_frame + (max_frame - min_frame) * TRAIN_RATIO
)

print("\n========== TEMPORAL SPLIT ==========")
print("First frame:", min_frame)
print("Last frame:", max_frame)
print("Training ends before frame:", split_frame)
print("Test starts at frame:", split_frame)

print(
    "Approximate training duration:",
    round((split_frame - min_frame) / FPS, 2),
    "seconds"
)

print(
    "Approximate test duration:",
    round((max_frame - split_frame) / FPS, 2),
    "seconds"
)

# ============================================================
# 3. PREPARE SOURCE AND FUTURE OBSERVATIONS
# ============================================================

base = df[
    ["grid_x", "grid_y", "frame", "behaviour_cluster"]
].copy()

base = base.rename(
    columns={
        "frame": "source_frame",
        "behaviour_cluster": "current_state"
    }
)

results = []
prediction_records = []


# ============================================================
# 4. EVALUATE EACH FORECASTING HORIZON
# ============================================================

for horizon in HORIZONS:

    print("\n" + "=" * 60)
    print(
        f"FORECAST HORIZON: {horizon} frames "
        f"({horizon / FPS:.3f} seconds)"
    )
    print("=" * 60)

    # Build a future lookup table.
    future = df[
        ["grid_x", "grid_y", "frame", "behaviour_cluster"]
    ].copy()

    future = future.rename(
        columns={
            "frame": "target_frame",
            "behaviour_cluster": "future_state"
        }
    )

    # For each source observation, explicitly calculate
    # the frame we want to predict.
    source = base.copy()

    source["target_frame"] = (
        source["source_frame"] + horizon
    )

    # Match the source region and its exact future frame.
    pairs = source.merge(
        future,
        on=["grid_x", "grid_y", "target_frame"],
        how="inner"
    )

    # Training pairs must lie entirely before the split.
    train = pairs[
        pairs["target_frame"] < split_frame
    ].copy()

    # Test pairs must begin at or after the split.
    test = pairs[
        pairs["source_frame"] >= split_frame
    ].copy()

    print("Matched pairs:", len(pairs))
    print("Training pairs:", len(train))
    print("Test pairs:", len(test))

    if len(train) == 0 or len(test) == 0:
        print("Insufficient pairs. Skipping this horizon.")
        continue

    # ========================================================
    # 5. LEARN TRANSITION PROBABILITIES FROM TRAINING DATA
    # ========================================================

    transition_counts = pd.crosstab(
        train["current_state"],
        train["future_state"]
    )

    transition_counts = transition_counts.reindex(
        index=states,
        columns=states,
        fill_value=0
    )

    transition_probabilities = transition_counts.div(
        transition_counts.sum(axis=1).replace(0, np.nan),
        axis=0
    )

    future_distribution = (
        train["future_state"]
        .value_counts(normalize=True)
        .reindex(states, fill_value=0)
    )

    for state in states:
        if transition_probabilities.loc[state].isna().all():
            transition_probabilities.loc[state] = (
                future_distribution
            )

    print("\nLearned transition probabilities:")
    print(transition_probabilities.round(4))

    # ========================================================
    # 6. GENERATE THREE PREDICTIONS
    # ========================================================

    y_true = test["future_state"].to_numpy()
    current = test["current_state"].to_numpy()

    # Baseline 1: Current state persists.
    persistence_predictions = current.copy()

    # Baseline 2: Always predict the most common
    # future state in training data.
    majority_state = int(
        train["future_state"].value_counts().idxmax()
    )

    majority_predictions = np.full(
        len(test),
        majority_state
    )

    # Model 3: Markov transition model.
    markov_predictions = np.array([
        int(transition_probabilities.loc[state].idxmax())
        for state in current
    ])

    methods = {
        "Persistence": persistence_predictions,
        "Majority": majority_predictions,
        "Markov": markov_predictions
    }

    # ========================================================
    # 7. EVALUATE PREDICTIONS
    # ========================================================

    print("\n========== TEST RESULTS ==========")

    for method_name, predictions in methods.items():

        accuracy = accuracy_score(
            y_true,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_true,
            predictions
        )

        macro_f1 = f1_score(
            y_true,
            predictions,
            labels=states,
            average="macro",
            zero_division=0
        )

        results.append({
            "horizon_frames": horizon,
            "horizon_seconds": horizon / FPS,
            "method": method_name,
            "test_pairs": len(test),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1
        })

        print(f"\n{method_name}")
        print("Accuracy:", round(accuracy, 4))
        print("Balanced accuracy:", round(balanced_accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))

        print("Confusion matrix:")
        print(
            confusion_matrix(
                y_true,
                predictions,
                labels=states
            )
        )

        for i in range(len(test)):

            prediction_records.append({
                "horizon_frames": horizon,
                "method": method_name,
                "grid_x": test.iloc[i]["grid_x"],
                "grid_y": test.iloc[i]["grid_y"],
                "source_frame": test.iloc[i]["source_frame"],
                "target_frame": test.iloc[i]["target_frame"],
                "current_state": current[i],
                "actual_future_state": y_true[i],
                "predicted_future_state": predictions[i],
                "correct": predictions[i] == y_true[i]
            })


    # ========================================================
    

# ============================================================
# 8. SAVE RESULTS: CSV, TXT AND PNG
# ============================================================

metrics_df = pd.DataFrame(results)
predictions_df = pd.DataFrame(prediction_records)

# CSV files
metrics_df.to_csv(METRICS_FILE, index=False)
predictions_df.to_csv(DETAILS_FILE, index=False)

# ------------------------------------------------------------
# A. SAVE TEXT REPORT
# ------------------------------------------------------------

report_file = OUTPUT_DIR / "forecasting_report_1A.txt"

with open(report_file, "w", encoding="utf-8") as f:

    f.write("=" * 70 + "\n")
    f.write("CROWD BEHAVIOUR STATE FORECASTING REPORT\n")
    f.write("=" * 70 + "\n\n")

    f.write("DATASET INFORMATION\n")
    f.write("-" * 40 + "\n")
    f.write(f"Total observations: {len(df)}\n")
    f.write(f"Behaviour states: {states}\n")
    f.write(f"Number of regions: {df[['grid_x', 'grid_y']].drop_duplicates().shape[0]}\n")
    f.write(f"Frame range: {min_frame} to {max_frame}\n")
    f.write(f"Training split frame: {split_frame}\n")
    f.write(f"Training ratio: {TRAIN_RATIO}\n\n")

    f.write("FORECASTING RESULTS\n")
    f.write("-" * 40 + "\n")

    if metrics_df.empty:
        f.write("No forecasting results were generated.\n")
    else:
        f.write(metrics_df.round(4).to_string(index=False))
        f.write("\n\n")

        for horizon in HORIZONS:
            horizon_data = metrics_df[
                metrics_df["horizon_frames"] == horizon
            ]

            f.write(
                f"\nHORIZON: {horizon} frames "
                f"({horizon / FPS:.3f} seconds)\n"
            )
            f.write("-" * 40 + "\n")

            for _, row in horizon_data.iterrows():
                f.write(
                    f"{row['method']}: "
                    f"Accuracy={row['accuracy']:.4f}, "
                    f"Balanced Accuracy={row['balanced_accuracy']:.4f}, "
                    f"Macro F1={row['macro_f1']:.4f}\n"
                )

    f.write("\n\nINTERPRETATION NOTES\n")
    f.write("-" * 40 + "\n")
    f.write(
        "Persistence predicts that the current state will remain unchanged.\n"
    )
    f.write(
        "Majority predicts the most common future state in training data.\n"
    )
    f.write(
        "Markov uses transition probabilities estimated from training data.\n"
    )
    f.write(
        "These results evaluate behaviour-state forecasting, "
        "not real-world bottleneck or emergency prediction.\n"
    )

print("\nText report saved:", report_file)

# ------------------------------------------------------------
# B. GENERATE PERFORMANCE VISUALIZATION
# ------------------------------------------------------------

if not metrics_df.empty:

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5)
    )

    metric_columns = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced Accuracy"),
        ("macro_f1", "Macro F1")
    ]

    for ax, (metric, title) in zip(axes, metric_columns):

        for method in metrics_df["method"].unique():

            method_data = metrics_df[
                metrics_df["method"] == method
            ].sort_values("horizon_seconds")

            ax.plot(
                method_data["horizon_seconds"],
                method_data[metric],
                marker="o",
                linewidth=2,
                label=method
            )

        ax.set_title(title)
        ax.set_xlabel("Forecast Horizon (seconds)")
        ax.set_ylabel(title)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(
        "Crowd Behaviour State Forecasting Performance",
        fontsize=15
    )

    plt.tight_layout()

    plot_file = OUTPUT_DIR / "forecasting_performance_1A.png"

    plt.savefig(
        plot_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Performance image saved:", plot_file)

else:
    print("No metrics available; performance plot not generated.")

# ------------------------------------------------------------
# C. FINAL OUTPUT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL FORECASTING COMPARISON")
print("=" * 70)

if not metrics_df.empty:
    print(metrics_df.round(4).to_string(index=False))

print("\n========== SAVED FILES ==========")
print("Metrics CSV:", METRICS_FILE)
print("Prediction CSV:", DETAILS_FILE)
print("Text report:", report_file)

if not metrics_df.empty:
    print("Performance PNG:", plot_file)

print("\nForecasting evaluation completed.")

