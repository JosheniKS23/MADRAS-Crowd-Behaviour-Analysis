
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

OUTPUT_DATA = OUTPUT_DIR / "collective_behaviour_clusters_1A.csv"
OUTPUT_PROFILE = OUTPUT_DIR / "collective_cluster_profiles_1A.csv"
OUTPUT_METRICS = OUTPUT_DIR / "collective_clustering_metrics_1A.csv"

RANDOM_STATE = 42
K_VALUES = range(2, 7)
EVALUATION_SAMPLE_SIZE = 8000

# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 65)
print("COLLECTIVE CROWD BEHAVIOUR DISCOVERY")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

print("\nTotal regional observations:", len(df))

# ============================================================
# 2. FILTER MULTI-PERSON REGIONS
# ============================================================

# We need at least two pedestrians to study collective
# regional movement behaviour.

model_df = df[
    df["pedestrian_count"] >= 2
].copy()

print(
    "Multi-pedestrian observations:",
    len(model_df)
)

print(
    "Percentage retained:",
    round(len(model_df) / len(df) * 100, 2),
    "%"
)

# ============================================================
# 3. SELECT BEHAVIOURAL FEATURES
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

X = model_df[feature_columns].copy()

print("\nSelected behavioural features:")
for col in feature_columns:
    print("-", col)

print("\nMissing values:")
print(X.isna().sum())

# ============================================================
# 4. IMPUTE AND STANDARDIZE
# ============================================================

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

print("\nFeature matrix:", X_scaled.shape)

# ============================================================
# 5. EVALUATE DIFFERENT CLUSTER COUNTS
# ============================================================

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

print("\n========== CLUSTER EVALUATION ==========")

for k in K_VALUES:

    print(f"\nTraining MiniBatch K-Means: K={k}")

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        batch_size=4096,
        n_init=10,
        max_iter=300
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

    metrics.append({
        "k": k,
        "silhouette_score": silhouette,
        "davies_bouldin_score": davies_bouldin,
        "inertia": model.inertia_
    })

    models[k] = model

    print("Silhouette:", round(silhouette, 4))
    print("Davies-Bouldin:", round(davies_bouldin, 4))
    print("Inertia:", round(model.inertia_, 2))

metrics_df = pd.DataFrame(metrics)

# ============================================================
# 6. SELECT INITIAL MODEL
# ============================================================

best_k = int(
    metrics_df.loc[
        metrics_df["silhouette_score"].idxmax(),
        "k"
    ]
)

best_model = models[best_k]

print("\n========== INITIAL MODEL SELECTION ==========")
print("Selected K:", best_k)

# ============================================================
# 7. ASSIGN COLLECTIVE BEHAVIOUR CLUSTERS
# ============================================================

model_df["behaviour_cluster"] = best_model.predict(
    X_scaled
)

# ============================================================
# 8. GENERATE CLUSTER PROFILES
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

profiles = model_df.groupby(
    "behaviour_cluster"
)[profile_columns].mean()

sizes = (
    model_df["behaviour_cluster"]
    .value_counts()
    .sort_index()
)

profiles["observation_count"] = sizes
profiles["percentage"] = (
    sizes / len(model_df) * 100
)

print("\n========== COLLECTIVE CLUSTER PROFILES ==========")
print(profiles.round(4).to_string())

# ============================================================
# 9. SAVE RESULTS
# ============================================================

model_df.to_csv(OUTPUT_DATA, index=False)

profiles.to_csv(OUTPUT_PROFILE)
metrics_df.to_csv(OUTPUT_METRICS, index=False)

print("\n========== OUTPUT FILES ==========")
print("Clustered observations:", OUTPUT_DATA)
print("Cluster profiles:", OUTPUT_PROFILE)
print("Clustering metrics:", OUTPUT_METRICS)

print("\nCollective behaviour discovery completed.")
