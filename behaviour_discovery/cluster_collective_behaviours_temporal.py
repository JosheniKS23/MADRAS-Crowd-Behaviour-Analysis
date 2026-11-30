
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, davies_bouldin_score


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    r"D:\CV\results\features\regional_features_1A.csv"
)

OUTPUT_DIR = Path(r"D:\CV\results\behaviour_discovery")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DATA = OUTPUT_DIR / "collective_behaviour_clusters_temporal_1A.csv"
OUTPUT_PROFILE = OUTPUT_DIR / "collective_cluster_profiles_temporal_1A.csv"
OUTPUT_METRICS = OUTPUT_DIR / "collective_clustering_metrics_temporal_1A.csv"

RANDOM_STATE = 42
K_VALUES = range(2, 7)
TRAIN_RATIO = 0.70
FPS = 30.0
EVALUATION_SAMPLE_SIZE = 8000


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 70)
print("LEAKAGE-SAFE COLLECTIVE BEHAVIOUR DISCOVERY")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nTotal regional observations:", len(df))


# ============================================================
# 2. FILTER MULTI-PERSON REGIONS
# ============================================================

model_df = df[
    df["pedestrian_count"] >= 2
].copy()

print("Multi-pedestrian observations:", len(model_df))


# ============================================================
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ============================================================

min_frame = int(model_df["frame"].min())
max_frame = int(model_df["frame"].max())

split_frame = int(
    min_frame + (max_frame - min_frame) * TRAIN_RATIO
)

train_df = model_df[
    model_df["frame"] < split_frame
].copy()

test_df = model_df[
    model_df["frame"] >= split_frame
].copy()

print("\n========== TEMPORAL SPLIT ==========")
print("First frame:", min_frame)
print("Last frame:", max_frame)
print("Split frame:", split_frame)

print("Training observations:", len(train_df))
print("Testing observations:", len(test_df))

print(
    "Training duration:",
    round((split_frame - min_frame) / FPS, 2),
    "seconds"
)

print(
    "Testing duration:",
    round((max_frame - split_frame) / FPS, 2),
    "seconds"
)

if len(train_df) == 0 or len(test_df) == 0:
    raise ValueError("Training or testing dataset is empty.")


# ============================================================
# 4. SELECT BEHAVIOURAL FEATURES
# ============================================================

feature_columns = [
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment"
]

print("\nSelected features:")
for column in feature_columns:
    print("-", column)

X_train_raw = train_df[feature_columns].copy()
X_test_raw = test_df[feature_columns].copy()

print("\nTraining missing values:")
print(X_train_raw.isna().sum())


# ============================================================
# 5. FIT IMPUTER AND SCALER ON TRAINING DATA ONLY
# ============================================================

print("\n========== TRAINING-ONLY PREPROCESSING ==========")

imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train_raw)
X_test_imputed = imputer.transform(X_test_raw)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

print("Training feature matrix:", X_train_scaled.shape)
print("Testing feature matrix:", X_test_scaled.shape)

print("Imputer fitted on training data only.")
print("Scaler fitted on training data only.")


# ============================================================
# 6. SELECT K USING TRAINING DATA ONLY
# ============================================================

rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(
    EVALUATION_SAMPLE_SIZE,
    len(X_train_scaled)
)

sample_indices = rng.choice(
    len(X_train_scaled),
    size=sample_size,
    replace=False
)

X_train_sample = X_train_scaled[sample_indices]

metrics = []
models = {}

print("\n========== TRAINING-ONLY CLUSTER EVALUATION ==========")

for k in K_VALUES:

    print(f"\nEvaluating K={k}")

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        batch_size=4096,
        n_init=10,
        max_iter=300
    )

    model.fit(X_train_scaled)

    sample_labels = model.predict(X_train_sample)

    silhouette = silhouette_score(
        X_train_sample,
        sample_labels
    )

    davies_bouldin = davies_bouldin_score(
        X_train_sample,
        sample_labels
    )

    metrics.append({
        "k": k,
        "training_silhouette": silhouette,
        "training_davies_bouldin": davies_bouldin,
        "training_inertia": model.inertia_
    })

    models[k] = model

    print("Training silhouette:", round(silhouette, 4))
    print("Training Davies-Bouldin:", round(davies_bouldin, 4))
    print("Training inertia:", round(model.inertia_, 2))


metrics_df = pd.DataFrame(metrics)


# ============================================================
# 7. SELECT BEST TRAINING MODEL
# ============================================================

best_k = int(
    metrics_df.loc[
        metrics_df["training_silhouette"].idxmax(),
        "k"
    ]
)

best_model = models[best_k]

print("\n========== SELECTED MODEL ==========")
print("Selected K:", best_k)


# ============================================================
# 8. ASSIGN TRAINING AND TEST CLUSTERS
# ============================================================

train_df["behaviour_cluster"] = best_model.predict(
    X_train_scaled
)

test_df["behaviour_cluster"] = best_model.predict(
    X_test_scaled
)

train_df["dataset_split"] = "train"
test_df["dataset_split"] = "test"

# Combine only after fitting and assigning independently.
clustered_df = pd.concat(
    [train_df, test_df],
    ignore_index=True
)

clustered_df = clustered_df.sort_values(
    ["grid_x", "grid_y", "frame"]
).reset_index(drop=True)

print("\n========== CLUSTER ASSIGNMENT ==========")

print("\nTraining cluster distribution:")
print(
    train_df["behaviour_cluster"]
    .value_counts(normalize=True)
    .sort_index()
    .round(4)
)

print("\nTesting cluster distribution:")
print(
    test_df["behaviour_cluster"]
    .value_counts(normalize=True)
    .sort_index()
    .round(4)
)


# ============================================================
# 9. GENERATE CLUSTER PROFILES
# ============================================================

profile_columns = [
    "pedestrian_count",
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment"
]

profiles = (
    clustered_df
    .groupby(["dataset_split", "behaviour_cluster"])[profile_columns]
    .mean()
)

sizes = (
    clustered_df
    .groupby(["dataset_split", "behaviour_cluster"])
    .size()
)

profiles["observation_count"] = sizes
profiles["percentage"] = (
    sizes /
    clustered_df.groupby("dataset_split")["behaviour_cluster"].transform("count")
    if False else np.nan
)

# Calculate percentages separately within each split.
profiles = profiles.reset_index()

profiles["percentage"] = profiles.apply(
    lambda row: (
        row["observation_count"] /
        len(train_df if row["dataset_split"] == "train" else test_df)
    ) * 100,
    axis=1
)

print("\n========== CLUSTER PROFILES ==========")
print(profiles.round(4).to_string(index=False))


# ============================================================
# 10. SAVE RESULTS
# ============================================================

clustered_df.to_csv(OUTPUT_DATA, index=False)

profiles.to_csv(
    OUTPUT_PROFILE,
    index=False
)

metrics_df.to_csv(
    OUTPUT_METRICS,
    index=False
)

print("\n========== OUTPUT FILES ==========")
print("Clustered observations:", OUTPUT_DATA)
print("Cluster profiles:", OUTPUT_PROFILE)
print("Clustering metrics:", OUTPUT_METRICS)


# ============================================================
# 11. FINAL VALIDATION
# ============================================================

print("\n========== FINAL VALIDATION ==========")

print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("Combined rows:", len(clustered_df))

print(
    "Training/test overlap:",
    set(train_df.index).intersection(set(test_df.index))
)

print(
    "Missing cluster labels:",
    clustered_df["behaviour_cluster"].isna().sum()
)

print(
    "Cluster labels:",
    sorted(clustered_df["behaviour_cluster"].unique())
)

print("\nLeakage-safe clustering completed.")
