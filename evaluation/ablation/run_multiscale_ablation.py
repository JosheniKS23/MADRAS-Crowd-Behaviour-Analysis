
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT = Path(
    r"D:\CV\results\behaviour_discovery"
    r"\collective_behaviour_clusters_temporal_1A.csv"
)

OUTPUT = Path(
    r"D:\CV\results\evaluation"
    r"\multiscale_ablation_1A"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

SPLIT_FRAME = 4438
HORIZONS = [5, 15, 30]
RANDOM_STATE = 42

# Feature groups are based on the regional dataset's
# aggregated motion, local interaction and regional flow data.

FEATURE_GROUPS = {
    "Motion statistics": [
        "mean_speed",
        "speed_std"
    ],

    "Local interaction": [
        "mean_local_density",
        "mean_local_speed_variation",
        "mean_local_flow_coherence",
        "mean_focal_alignment"
    ],

    "Regional crowd": [
        "pedestrian_count",
        "regional_mean_flow_speed",
        "regional_direction_disagreement"
    ],

    "Full multiscale": [
        "mean_speed",
        "speed_std",
        "mean_local_density",
        "mean_local_speed_variation",
        "mean_local_flow_coherence",
        "mean_focal_alignment",
        "pedestrian_count",
        "regional_mean_flow_speed",
        "regional_direction_disagreement"
    ]
}

MODELS = ["Logistic Regression", "Random Forest"]

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 75)
print("MULTISCALE FEATURE ABLATION STUDY")
print("=" * 75)

df = pd.read_csv(INPUT)

required = [
    "frame",
    "grid_x",
    "grid_y",
    "behaviour_cluster",
    "dataset_split"
]

for columns in FEATURE_GROUPS.values():
    required.extend(columns)

missing = sorted(set(required) - set(df.columns))

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["frame"] = df["frame"].astype(int)
df["behaviour_cluster"] = df["behaviour_cluster"].astype(int)

df = df.sort_values(
    ["grid_x", "grid_y", "frame"]
).reset_index(drop=True)

if df.duplicated(
    ["grid_x", "grid_y", "frame"]
).any():
    raise ValueError("Duplicate region-frame observations found.")

print("\nDataset observations:", len(df))
print("Training observations:", (df.dataset_split == "train").sum())
print("Testing observations:", (df.dataset_split == "test").sum())

# ============================================================
# 3. CREATE FUTURE-STATE PAIRS
# ============================================================


def create_pairs(data, horizon):

    # Include all feature columns in the source observations.
    all_features = sorted(set(
        feature
        for feature_list in FEATURE_GROUPS.values()
        for feature in feature_list
    ))

    source_columns = [
        "frame",
        "grid_x",
        "grid_y",
        "behaviour_cluster"
    ] + all_features

    source = data[source_columns].copy()

    source = source.rename(columns={
        "frame": "source_frame",
        "behaviour_cluster": "current_state"
    })

    source["target_frame"] = source["source_frame"] + horizon

    target = data[
        ["frame", "grid_x", "grid_y", "behaviour_cluster"]
    ].copy()

    target = target.rename(columns={
        "frame": "target_frame",
        "behaviour_cluster": "future_state"
    })

    pairs = source.merge(
        target,
        on=["grid_x", "grid_y", "target_frame"],
        how="inner",
        validate="one_to_one"
    )

    train = pairs[
        (pairs.source_frame < SPLIT_FRAME)
        & (pairs.target_frame < SPLIT_FRAME)
    ].copy()

    test = pairs[
        (pairs.source_frame >= SPLIT_FRAME)
        & (pairs.target_frame >= SPLIT_FRAME)
    ].copy()

    return train, test



# ============================================================
# 4. METRICS
# ============================================================

def evaluate(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "macro_f1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "cluster_1_precision": precision_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),
        "cluster_1_recall": recall_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),
        "cluster_1_f1": f1_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        )
    }


# ============================================================
# 5. RUN ABLATION EXPERIMENTS
# ============================================================

results = []

for horizon in HORIZONS:

    print("\n" + "=" * 75)
    print(f"HORIZON: {horizon} frames ({horizon / 30:.3f} seconds)")
    print("=" * 75)

    train, test = create_pairs(df, horizon)

    print("Training pairs:", len(train))
    print("Testing pairs:", len(test))

    if train.empty or test.empty:
        print("Insufficient pairs. Skipping.")
        continue

    y_train = train["future_state"]
    y_test = test["future_state"]

    # Persistence reference: current state remains unchanged.
    persistence_pred = test["current_state"].to_numpy()

    persistence_metrics = evaluate(
        y_test, persistence_pred
    )

    results.append({
        "horizon_frames": horizon,
        "horizon_seconds": horizon / 30,
        "feature_group": "Persistence baseline",
        "model": "Persistence",
        "number_of_features": 0,
        "training_pairs": len(train),
        "testing_pairs": len(test),
        **persistence_metrics
    })

    print("\nPersistence Macro F1:",
          round(persistence_metrics["macro_f1"], 4))

    for group_name, features in FEATURE_GROUPS.items():

        print(f"\nFeature group: {group_name}")
        print("Features:", features)

        X_train = train[features]
        X_test = test[features]

        for model_name in MODELS:

            if model_name == "Logistic Regression":

                model = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE
                    ))
                ])

            else:

                model = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("classifier", RandomForestClassifier(
                        n_estimators=300,
                        max_depth=15,
                        min_samples_split=10,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1
                    ))
                ])

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            metrics = evaluate(y_test, predictions)

            result = {
                "horizon_frames": horizon,
                "horizon_seconds": horizon / 30,
                "feature_group": group_name,
                "model": model_name,
                "number_of_features": len(features),
                "training_pairs": len(train),
                "testing_pairs": len(test),
                **metrics
            }

            results.append(result)

            print(
                f"  {model_name}: "
                f"Balanced Accuracy = {metrics['balanced_accuracy']:.4f}, "
                f"Macro F1 = {metrics['macro_f1']:.4f}, "
                f"Cluster 1 Recall = {metrics['cluster_1_recall']:.4f}"
            )


# ============================================================
# 6. SAVE RESULTS
# ============================================================

if not results:
    raise RuntimeError("No ablation results were generated.")

results_df = pd.DataFrame(results)

results_path = OUTPUT / "multiscale_ablation_results.csv"

results_df.to_csv(
    results_path,
    index=False
)

# ============================================================
# 7. GENERATE COMPARISON TABLE
# ============================================================

print("\n" + "=" * 75)
print("MULTISCALE ABLATION SUMMARY")
print("=" * 75)

for horizon in HORIZONS:

    subset = results_df[
        results_df.horizon_frames == horizon
    ].sort_values(
        "macro_f1",
        ascending=False
    )

    print(f"\nHORIZON: {horizon / 30:.3f} seconds")

    print(
        subset[
            [
                "feature_group",
                "model",
                "balanced_accuracy",
                "macro_f1",
                "cluster_1_recall"
            ]
        ].round(4).to_string(index=False)
    )

print("\nResults saved to:")
print(results_path)

print("\nMULTISCALE ABLATION STUDY COMPLETED.")
