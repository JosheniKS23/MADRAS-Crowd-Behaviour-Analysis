
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    r"D:\CV\results\features\regional_features_1A.csv"
)

OUTPUT_DIR = Path(r"D:\CV\results\behaviour_discovery")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DATA = OUTPUT_DIR / "regional_behaviour_clusters_1A.csv"
OUTPUT_PROFILE = OUTPUT_DIR / "cluster_profiles_1A.csv"
OUTPUT_METRICS = OUTPUT_DIR / "clustering_metrics_1A.csv"

RANDOM_STATE = 42

# Test multiple cluster counts.
K_VALUES = range(3, 9)

# Number of observations used for silhouette evaluation.
EVALUATION_SAMPLE_SIZE = 8000

# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 65)
print("UNSUPERVISED CROWD BEHAVIOUR DISCOVERY")
print("=" * 65)

print("\nLoading regional dataset...")

df = pd.read_csv(INPUT_FILE)

print("Input observations:", len(df))

# ============================================================
# 2. SELECT MODELLING FEATURES
# ============================================================

feature_columns = [
    "regional_density",
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_focal_alignment"
]

X = df[feature_columns].copy()

# Regional coherence is mathematically uninformative
# when only one pedestrian is present.
#
# Mask it indirectly through the disagreement feature:
# disagreement is zero for a single pedestrian because
# its direction vector has unit magnitude.
#
# Therefore, we use the number of pedestrians as an
# additional support feature and do not use the
# single-person regional coherence value.

X["multi_pedestrian_support"] = (
    df["pedestrian_count"] >= 2
).astype(int)

# For single-pedestrian regions, local alignment can
# still be meaningful because it is computed using
# neighbours outside the grid cell.
#
# Missing local features are retained for imputation.

print("\nSelected features:")
for column in X.columns:
    print("-", column)

print("\nMissing values before imputation:")
print(X.isna().sum())

# ============================================================
# 3. HANDLE MISSING VALUES
# ============================================================

imputer = SimpleImputer(strategy="median")

X_imputed = imputer.fit_transform(X)

# ============================================================
# 4. STANDARDIZE FEATURES
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_imputed)

print("\nStandardization completed.")
print("Modelling matrix shape:", X_scaled.shape)

# ============================================================
# 5. TEST DIFFERENT CLUSTER COUNTS
# ============================================================

print("\n========== CLUSTER COUNT EVALUATION ==========")

rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(
    EVALUATION_SAMPLE_SIZE,
    len(X_scaled)
)

sample_indices = rng.choice(
    len(X_scaled),
    size=sample_size,
    replace=False
)

X_sample = X_scaled[sample_indices]

metrics = []
models = {}

for k in K_VALUES:

    print(f"\nTraining MiniBatch K-Means: k={k}")

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        batch_size=4096,
        n_init=5,
        max_iter=200
    )

    model.fit(X_scaled)

    sample_labels = model.predict(X_sample)

    silhouette = silhouette_score(
        X_sample,
        sample_labels
    )

    davies_bouldin = davies_bouldin_score(
        X_sample,
        sample_labels
    )

    inertia = model.inertia_

    metrics.append({
        "k": k,
        "silhouette_score": silhouette,
        "davies_bouldin_score": davies_bouldin,
        "inertia": inertia
    })

    models[k] = model

    print("Silhouette score:", round(silhouette, 4))
    print("Davies-Bouldin score:", round(davies_bouldin, 4))
    print("Inertia:", round(inertia, 2))

# ============================================================
# 6. SELECT INITIAL MODEL
# ============================================================

metrics_df = pd.DataFrame(metrics)

# Use silhouette as an initial selection criterion.
# This is not proof that the chosen k represents
# the true number of crowd behaviour states.

best_k = int(
    metrics_df.loc[
        metrics_df["silhouette_score"].idxmax(),
        "k"
    ]
)

best_model = models[best_k]

print("\n========== INITIAL MODEL SELECTION ==========")

print("Selected cluster count:", best_k)

# ============================================================
# 7. PREDICT CROWD BEHAVIOUR STATES
# ============================================================

print("\nAssigning behaviour clusters...")

df["behaviour_cluster"] = best_model.predict(X_scaled)

# ============================================================
# 8. GENERATE CLUSTER PROFILES
# ============================================================

print("\n========== CLUSTER PROFILES ==========")

profile_features = [
    "pedestrian_count",
    "regional_density",
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_focal_alignment"
]

profiles = df.groupby(
    "behaviour_cluster"
)[profile_features].mean()

cluster_sizes = df["behaviour_cluster"].value_counts().sort_index()

profiles["observation_count"] = cluster_sizes
profiles["percentage"] = (
    cluster_sizes / len(df) * 100
)

print(profiles.round(4).to_string())

# ============================================================
# 9. SAVE OUTPUTS
# ============================================================

df.to_csv(OUTPUT_DATA, index=False)

profiles.to_csv(OUTPUT_PROFILE)

metrics_df.to_csv(
    OUTPUT_METRICS,
    index=False
)

print("\n========== OUTPUT FILES ==========")

print("Clustered dataset:", OUTPUT_DATA)
print("Cluster profiles:", OUTPUT_PROFILE)
print("Evaluation metrics:", OUTPUT_METRICS)

print("\nClustering completed successfully.")
