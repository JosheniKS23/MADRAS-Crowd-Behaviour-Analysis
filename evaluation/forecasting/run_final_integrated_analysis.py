import os
import warnings
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

INPUT = r"results/multi_sequence_validation/all_collective_regional_features.csv"
OUT = r"results/final_integrated_analysis"

os.makedirs(OUT, exist_ok=True)

FEATURES = [
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment",
    "pedestrian_count"
]

HORIZONS = [1, 5, 15, 30]
RANDOM_STATE = 42

# ============================================================
# 1. LOAD AND VALIDATE DATA
# ============================================================

print("\n[1/7] Loading combined dataset...")

df = pd.read_csv(INPUT)

required = [
    "sequence_id", "frame", "grid_x", "grid_y"
] + FEATURES

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.dropna(subset=["sequence_id", "frame"]).copy()
df["frame"] = df["frame"].astype(int)

keys = ["sequence_id", "frame", "grid_x", "grid_y"]

if df.duplicated(keys).any():
    raise ValueError("Duplicate sequence-frame-grid records detected.")

df = df.sort_values(
    ["sequence_id", "frame", "grid_x", "grid_y"]
).reset_index(drop=True)

print("Observations:", len(df))
print("Sequences:", df["sequence_id"].nunique())

# ============================================================
# 2. CHRONOLOGICAL TRAIN/TEST SPLIT
# ============================================================

print("\n[2/7] Creating per-recording chronological splits...")

cutoffs = {}

for seq, group in df.groupby("sequence_id"):
    frames = np.sort(group["frame"].unique())
    split_index = int(len(frames) * 0.70)
    split_index = min(max(split_index, 1), len(frames) - 1)
    cutoffs[seq] = int(frames[split_index])

df["split"] = df.apply(
    lambda r: "train" if r["frame"] < cutoffs[r["sequence_id"]]
    else "test",
    axis=1
)

split_report = (
    df.groupby(["sequence_id", "split"])
      .agg(observations=("frame", "size"),
           unique_frames=("frame", "nunique"))
      .reset_index()
)

split_report.to_csv(
    os.path.join(OUT, "chronological_split_report.csv"),
    index=False
)

print(split_report.to_string(index=False))

# ============================================================
# 3. TRAIN-ONLY BEHAVIOUR DISCOVERY
# ============================================================

print("\n[3/7] Fitting shared behaviour model on training data only...")

train_mask = df["split"].eq("train")
X_train_raw = df.loc[train_mask, FEATURES]

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_imp = imputer.fit_transform(X_train_raw)
X_train_scaled = scaler.fit_transform(X_train_imp)

clusterer = MiniBatchKMeans(
    n_clusters=2,
    random_state=RANDOM_STATE,
    batch_size=8192,
    n_init=10,
    max_iter=300
)

clusterer.fit(X_train_scaled)

# Assign the same trained model to both train and test observations.
X_all_imp = imputer.transform(df[FEATURES])
X_all_scaled = scaler.transform(X_all_imp)

raw_clusters = clusterer.predict(X_all_scaled)

# Canonicalise using the training-fitted standardised feature space.
# Higher score = slower, less coordinated behaviour.
score_weights = {
    "mean_speed": -1,
    "regional_mean_flow_speed": -1,
    "regional_direction_disagreement": 1,
    "mean_local_flow_coherence": -1,
    "mean_focal_alignment": -1
}

feature_indices = {
    name: FEATURES.index(name) for name in score_weights
}

cluster_scores = {}

for cluster_id in range(2):
    centre = clusterer.cluster_centers_[cluster_id]

    score = sum(
        score_weights[name] * centre[feature_indices[name]]
        for name in score_weights
    )

    cluster_scores[cluster_id] = score

slower_cluster = max(cluster_scores, key=cluster_scores.get)

df["state"] = np.where(
    raw_clusters == slower_cluster,
    "slower_less_aligned",
    "faster_more_aligned"
)

df["state_code"] = (
    df["state"].map({
        "faster_more_aligned": 0,
        "slower_less_aligned": 1
    }).astype(int)
)

# Save the state-labelled dataset.
df.to_csv(
    os.path.join(OUT, "all_behaviour_states.csv"),
    index=False
)

state_summary = (
    df.groupby(["sequence_id", "split", "state"])
      .size()
      .rename("observations")
      .reset_index()
)

state_summary.to_csv(
    os.path.join(OUT, "behaviour_state_distribution.csv"),
    index=False
)

print("\nTraining cluster scores:", cluster_scores)
print("\nState distribution:")
print(state_summary.to_string(index=False))

# ============================================================
# 4. CREATE STRICT SAME-CELL TEMPORAL PAIRS
# ============================================================

print("\n[4/7] Preparing temporal transition pairs...")

df["_row_id"] = np.arange(len(df))

future = df[
    ["sequence_id", "grid_x", "grid_y", "frame",
     "state_code", "split"]
].rename(columns={
    "frame": "target_frame",
    "state_code": "future_state",
    "split": "future_split"
})

def make_pairs(horizon):
    source = df[
        ["_row_id", "sequence_id", "grid_x", "grid_y",
         "frame", "state_code", "split"]
    ].copy()

    source["target_frame"] = source["frame"] + horizon

    pairs = source.merge(
        future,
        on=["sequence_id", "grid_x", "grid_y", "target_frame"],
        how="inner"
    )

    return pairs

# ============================================================
# 5. TRANSITION ANALYSIS
# ============================================================

print("\n[5/7] Analysing one-frame transitions...")

pairs_1 = make_pairs(1)

transition_counts = (
    pairs_1.groupby(["state_code", "future_state"])
    .size()
    .unstack(fill_value=0)
    .reindex(index=[0, 1], columns=[0, 1], fill_value=0)
)

transition_probabilities = transition_counts.div(
    transition_counts.sum(axis=1).replace(0, np.nan),
    axis=0
)

transition_counts.to_csv(
    os.path.join(OUT, "transition_counts.csv")
)

transition_probabilities.to_csv(
    os.path.join(OUT, "transition_probabilities.csv")
)

print("\nTransition counts:")
print(transition_counts)

print("\nTransition probabilities:")
print(transition_probabilities.round(4))

# ============================================================
# 6. FORECASTING EXPERIMENT
# ============================================================

print("\n[6/7] Running forecasting models...")

# Imputed and scaled features are indexed by the original dataframe row.
X_scaled = X_all_scaled
X_imputed = X_all_imp

aggregate_results = []
sequence_results = []

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
    }

for horizon in HORIZONS:

    print(f"\nForecast horizon: {horizon} frames")

    pairs = make_pairs(horizon)

    train_pairs = pairs[
        (pairs["split"] == "train") &
        (pairs["future_split"] == "train")
    ].copy()

    test_pairs = pairs[
        (pairs["split"] == "test") &
        (pairs["future_split"] == "test")
    ].copy()

    if len(train_pairs) == 0 or len(test_pairs) == 0:
        print("Insufficient pairs. Skipping.")
        continue

    train_ids = train_pairs["_row_id"].to_numpy()
    test_ids = test_pairs["_row_id"].to_numpy()

    y_train = train_pairs["future_state"].to_numpy()
    y_test = test_pairs["future_state"].to_numpy()

    # Current-state persistence baseline.
    persistence_pred = test_pairs["state_code"].to_numpy()

    # Logistic Regression.
    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    lr.fit(X_scaled[train_ids], y_train)
    lr_pred = lr.predict(X_scaled[test_ids])

    # Random Forest.
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf.fit(X_imputed[train_ids], y_train)
    rf_pred = rf.predict(X_imputed[test_ids])

    predictions = {
        "Persistence": persistence_pred,
        "LogisticRegression": lr_pred,
        "RandomForest": rf_pred
    }

    for model_name, prediction in predictions.items():

        metrics = calculate_metrics(y_test, prediction)

        aggregate_results.append({
            "horizon_frames": horizon,
            "horizon_seconds": horizon / 30,
            "model": model_name,
            "train_pairs": len(train_pairs),
            "test_pairs": len(test_pairs),
            **metrics
        })

        # Per-recording evaluation on the same held-out predictions.
        evaluation = test_pairs[
            ["sequence_id"]
        ].copy()

        evaluation["actual"] = y_test
        evaluation["predicted"] = prediction

        for seq, group in evaluation.groupby("sequence_id"):

            if group["actual"].nunique() < 2:
                # Retain the result, but flag that balanced metrics
                # are not informative for a single-class subset.
                pass

            seq_metrics = calculate_metrics(
                group["actual"], group["predicted"]
            )

            sequence_results.append({
                "sequence_id": seq,
                "horizon_frames": horizon,
                "horizon_seconds": horizon / 30,
                "model": model_name,
                "test_pairs": len(group),
                **seq_metrics
            })

        print(
            f"{model_name:20s} | "
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"Balanced={metrics['balanced_accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f}"
        )

# ============================================================
# 7. SAVE FINAL RESULTS
# ============================================================

print("\n[7/7] Saving final experiment outputs...")

aggregate_df = pd.DataFrame(aggregate_results)
sequence_df = pd.DataFrame(sequence_results)

aggregate_df.to_csv(
    os.path.join(OUT, "forecasting_aggregate_results.csv"),
    index=False
)

sequence_df.to_csv(
    os.path.join(OUT, "forecasting_per_sequence_results.csv"),
    index=False
)

# Compact report.
report_path = os.path.join(OUT, "FINAL_EXPERIMENT_REPORT.txt")

with open(report_path, "w", encoding="utf-8") as f:

    f.write("MULTI-SEQUENCE CROWD BEHAVIOUR ANALYSIS\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Total observations: {len(df)}\n")
    f.write(f"Sequences: {df['sequence_id'].nunique()}\n")
    f.write(f"Training observations: {train_mask.sum()}\n")
    f.write(f"Testing observations: {(~train_mask).sum()}\n\n")

    f.write("BEHAVIOUR STATE DISTRIBUTION\n")
    f.write(state_summary.to_string(index=False))
    f.write("\n\nTRANSITION COUNTS\n")
    f.write(transition_counts.to_string())
    f.write("\n\nTRANSITION PROBABILITIES\n")
    f.write(transition_probabilities.round(4).to_string())

    f.write("\n\nAGGREGATE FORECASTING RESULTS\n")
    f.write(aggregate_df.round(4).to_string(index=False))

    f.write("\n\nPER-SEQUENCE FORECASTING RESULTS\n")
    f.write(sequence_df.round(4).to_string(index=False))

print("\nCOMPLETE.")
print("Results directory:", OUT)
print("\nAggregate forecasting results:")
print(aggregate_df.round(4).to_string(index=False))

print("\nPer-sequence results saved.")
print("Report:", report_path)
