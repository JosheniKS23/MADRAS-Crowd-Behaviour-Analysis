
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

INPUT = Path(
    r"D:\CV\results\behaviour_discovery"
    r"\collective_behaviour_clusters_temporal_1A.csv"
)

OUTPUT = Path(
    r"D:\CV\results\transition_prediction"
    r"\feature_based_forecasting_1A"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

SPLIT_FRAME = 4438

# 30 FPS
HORIZONS = [5, 15, 30]

# Behavioural and multiscale features
FEATURES = [
    "pedestrian_count",
    "regional_density",
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment"
]

RANDOM_STATE = 42

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 75)
print("FEATURE-BASED CROWD BEHAVIOUR STATE FORECASTING")
print("=" * 75)

df = pd.read_csv(INPUT)

required_columns = (
    FEATURES
    + [
        "frame",
        "grid_x",
        "grid_y",
        "behaviour_cluster",
        "dataset_split"
    ]
)

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["frame"] = df["frame"].astype(int)
df["behaviour_cluster"] = df["behaviour_cluster"].astype(int)

df = df.sort_values(
    ["grid_x", "grid_y", "frame"]
).reset_index(drop=True)

print("\nDataset loaded successfully.")
print("Total observations:", len(df))
print("Features:", len(FEATURES))
print("Training observations:", (df["dataset_split"] == "train").sum())
print("Testing observations:", (df["dataset_split"] == "test").sum())

# Ensure one observation per region and frame
duplicate_count = df.duplicated(
    subset=["grid_x", "grid_y", "frame"]
).sum()

if duplicate_count > 0:
    raise ValueError(
        f"Found {duplicate_count} duplicate region-frame observations."
    )

# ============================================================
# 3. CREATE FUTURE-STATE PREDICTION PAIRS
# ============================================================

def create_prediction_pairs(data, horizon):

    source = data[
        ["grid_x", "grid_y", "frame",
         "behaviour_cluster", "dataset_split"]
        + FEATURES
    ].copy()

    source = source.rename(
        columns={
            "frame": "source_frame",
            "behaviour_cluster": "current_state",
            "dataset_split": "source_split"
        }
    )

    target = data[
        ["grid_x", "grid_y", "frame", "behaviour_cluster"]
    ].copy()

    target = target.rename(
        columns={
            "frame": "target_frame",
            "behaviour_cluster": "future_state"
        }
    )

    # Match the same spatial region at the future frame.
    source["target_frame"] = source["source_frame"] + horizon

    pairs = source.merge(
        target,
        on=["grid_x", "grid_y", "target_frame"],
        how="inner",
        validate="one_to_one"
    )

    # Training: source and target must both be before split.
    train_pairs = pairs[
        (pairs["source_frame"] < SPLIT_FRAME)
        & (pairs["target_frame"] < SPLIT_FRAME)
    ].copy()

    # Testing: source and target must both be in test period.
    test_pairs = pairs[
        (pairs["source_frame"] >= SPLIT_FRAME)
        & (pairs["target_frame"] >= SPLIT_FRAME)
    ].copy()

    return train_pairs, test_pairs


# ============================================================
# 4. EVALUATION FUNCTION
# ============================================================

def calculate_metrics(y_true, y_pred):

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
# 5. TRAIN AND EVALUATE MODELS
# ============================================================

all_metrics = []
all_predictions = []

for horizon in HORIZONS:

    print("\n" + "=" * 75)
    print(f"FORECAST HORIZON: {horizon} FRAMES")
    print(f"Forecast time: {horizon / 30:.3f} seconds")
    print("=" * 75)

    train_pairs, test_pairs = create_prediction_pairs(
        df, horizon
    )

    print("\nTraining pairs:", len(train_pairs))
    print("Testing pairs:", len(test_pairs))

    if len(train_pairs) == 0 or len(test_pairs) == 0:
        print("Insufficient pairs. Skipping this horizon.")
        continue

    X_train = train_pairs[FEATURES]
    y_train = train_pairs["future_state"]

    X_test = test_pairs[FEATURES]
    y_test = test_pairs["future_state"]

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True).sort_index().round(4))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True).sort_index().round(4))

    if y_train.nunique() < 2:
        print("Only one training class is available. Skipping.")
        continue

    predictions = {}

    # --------------------------------------------------------
    # MODEL 1: PERSISTENCE BASELINE
    # Predict that the current state will continue.
    # --------------------------------------------------------

    predictions["Persistence"] = (
        test_pairs["current_state"].to_numpy()
    )

    # --------------------------------------------------------
    # MODEL 2: MAJORITY BASELINE
    # Always predict the most frequent training target state.
    # --------------------------------------------------------

    majority_class = y_train.mode().iloc[0]

    predictions["Majority"] = np.full(
        len(y_test),
        majority_class
    )

    # --------------------------------------------------------
    # MODEL 3: MARKOV TRANSITION MODEL
    # Learn transition probabilities using training pairs.
    # --------------------------------------------------------

    transition_counts = pd.crosstab(
        train_pairs["current_state"],
        train_pairs["future_state"]
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0
    )

    transition_probabilities = transition_counts.div(
        transition_counts.sum(axis=1).replace(0, np.nan),
        axis=0
    ).fillna(0)

    markov_predictions = []

    for current_state in test_pairs["current_state"]:

        probabilities = transition_probabilities.loc[
            current_state
        ].to_numpy()

        markov_predictions.append(
            int(np.argmax(probabilities))
        )

    predictions["Markov"] = np.array(
        markov_predictions
    )

    # --------------------------------------------------------
    # MODEL 4: LOGISTIC REGRESSION
    # Imputation and scaling are fitted on training only.
    # --------------------------------------------------------

    logistic_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])

    logistic_model.fit(X_train, y_train)

    predictions["Logistic Regression"] = (
        logistic_model.predict(X_test)
    )

    # --------------------------------------------------------
    # MODEL 5: RANDOM FOREST
    # Nonlinear feature-based prediction.
    # --------------------------------------------------------

    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    random_forest.fit(X_train, y_train)

    predictions["Random Forest"] = (
        random_forest.predict(X_test)
    )

    # --------------------------------------------------------
    # EVALUATE ALL MODELS
    # --------------------------------------------------------

    print("\nMODEL PERFORMANCE")
    print("-" * 75)

    for model_name, y_pred in predictions.items():

        metrics = calculate_metrics(
            y_test,
            y_pred
        )

        metrics["horizon_frames"] = horizon
        metrics["horizon_seconds"] = horizon / 30
        metrics["model"] = model_name
        metrics["training_pairs"] = len(train_pairs)
        metrics["testing_pairs"] = len(test_pairs)

        all_metrics.append(metrics)

        print(f"\n{model_name}")
        for metric_name, value in metrics.items():
            if isinstance(value, (float, np.floating)):
                print(f"  {metric_name}: {value:.4f}")

        print("\nConfusion matrix:")
        print(
            confusion_matrix(
                y_test,
                y_pred,
                labels=[0, 1]
            )
        )

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=[
                    "Cluster 0",
                    "Cluster 1"
                ],
                zero_division=0
            )
        )

        # Save individual predictions.
        prediction_df = test_pairs[
            [
                "source_frame",
                "target_frame",
                "grid_x",
                "grid_y",
                "current_state",
                "future_state"
            ]
        ].copy()

        prediction_df["predicted_state"] = y_pred
        prediction_df["model"] = model_name
        prediction_df["horizon_frames"] = horizon

        all_predictions.append(prediction_df)


# ============================================================
# 6. SAVE RESULTS
# ============================================================

if not all_metrics:
    raise RuntimeError(
        "No forecasting results were produced. "
        "Check the dataset and split."
    )

metrics_df = pd.DataFrame(all_metrics)

metrics_df = metrics_df[
    [
        "model",
        "horizon_frames",
        "horizon_seconds",
        "training_pairs",
        "testing_pairs",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "cluster_1_precision",
        "cluster_1_recall",
        "cluster_1_f1"
    ]
]

metrics_path = OUTPUT / "forecasting_model_comparison.csv"

metrics_df.to_csv(
    metrics_path,
    index=False
)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions_path = OUTPUT / "forecasting_predictions.csv"

predictions_df.to_csv(
    predictions_path,
    index=False
)

# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL FORECASTING COMPARISON")
print("=" * 75)

print(
    metrics_df.round(4).to_string(index=False)
)

print("\nResults saved to:")
print(metrics_path)

print(predictions_path)

print("\nFEATURE-BASED FORECASTING COMPLETED.")
