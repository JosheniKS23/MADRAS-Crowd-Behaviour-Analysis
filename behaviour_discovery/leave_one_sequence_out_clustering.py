
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(r"D:\CV\results\multi_sequence_validation")
OUT = Path(r"D:\CV\results\cross_sequence_clustering")
OUT.mkdir(parents=True, exist_ok=True)

DATA_PATH = ROOT / "all_collective_regional_features.csv"

SEQUENCES = [f"TopView_{x}" for x in
             ["1A", "1B", "1C", "2A", "2B", "2C", "2D", "2E", "2F"]]

FEATURES = [
    "mean_speed",
    "speed_std",
    "regional_mean_flow_speed",
    "regional_direction_disagreement",
    "mean_local_density",
    "mean_local_speed_variation",
    "mean_local_flow_coherence",
    "mean_focal_alignment",
    "pedestrian_count",
]

RANDOM_STATE = 42
K_VALUES = [2, 3, 4, 5]
SILHOUETTE_SAMPLE_SIZE = 8000


def make_model(k):
    return MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        batch_size=4096,
        n_init=5,
        max_iter=100,
        reassignment_ratio=0.01
    )


def evaluate_training_k(X_train, k):
    model = make_model(k)
    model.fit(X_train)

    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(SILHOUETTE_SAMPLE_SIZE, len(X_train))
    indices = rng.choice(len(X_train), size=sample_size, replace=False)
    sample = X_train[indices]

    labels = model.predict(sample)
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        return np.nan, np.nan

    silhouette = silhouette_score(
        sample, labels, metric="euclidean"
    )
    db_index = davies_bouldin_score(sample, labels)

    return silhouette, db_index


print("=" * 95)
print("LEAVE-ONE-SEQUENCE-OUT CROWD BEHAVIOUR DISCOVERY")
print("=" * 95)

df = pd.read_csv(DATA_PATH)

required = ["sequence_id", "frame", "grid_x", "grid_y"] + FEATURES
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[df["sequence_id"].isin(SEQUENCES)].copy()

print(f"Total collective records: {len(df):,}")
print(f"Sequences: {df['sequence_id'].nunique()}")
print(f"Features: {len(FEATURES)}")

# ---------------------------------------------------------
# PHASE 1: Select K using training recordings only
# ---------------------------------------------------------

fold_k_results = []

print("\nPHASE 1: Training-only K selection")

for held_out in SEQUENCES:
    train_df = df[df["sequence_id"] != held_out]

    X_train_raw = train_df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = imputer.fit_transform(X_train_raw)
    X_train = scaler.fit_transform(X_train)

    print(f"\nHeld out: {held_out} | Training rows: {len(train_df):,}")

    for k in K_VALUES:
        silhouette, db_index = evaluate_training_k(X_train, k)

        fold_k_results.append({
            "held_out_sequence": held_out,
            "k": k,
            "training_silhouette": silhouette,
            "training_davies_bouldin": db_index,
        })

        print(
            f"  K={k}: silhouette={silhouette:.4f}, "
            f"Davies-Bouldin={db_index:.4f}"
        )

k_results = pd.DataFrame(fold_k_results)
k_results.to_csv(OUT / "loso_k_selection.csv", index=False)

k_summary = (
    k_results.groupby("k")
    .agg(
        mean_silhouette=("training_silhouette", "mean"),
        std_silhouette=("training_silhouette", "std"),
        mean_davies_bouldin=("training_davies_bouldin", "mean"),
        std_davies_bouldin=("training_davies_bouldin", "std"),
    )
    .reset_index()
)

k_summary.to_csv(OUT / "k_selection_summary.csv", index=False)

selected_k = int(
    k_summary.loc[k_summary["mean_silhouette"].idxmax(), "k"]
)

print("\nK SELECTION SUMMARY")
print(k_summary.to_string(index=False))
print(f"\nSelected K based on mean training silhouette: {selected_k}")

# ---------------------------------------------------------
# PHASE 2: Fit on eight sequences, assign the held-out one
# ---------------------------------------------------------

print("\nPHASE 2: Held-out sequence evaluation")

prevalence_rows = []
profile_rows = []

for held_out in SEQUENCES:
    train_df = df[df["sequence_id"] != held_out].copy()
    test_df = df[df["sequence_id"] == held_out].copy()

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = imputer.fit_transform(
        train_df[FEATURES].replace([np.inf, -np.inf], np.nan)
    )
    X_test = imputer.transform(
        test_df[FEATURES].replace([np.inf, -np.inf], np.nan)
    )

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = make_model(selected_k)
    model.fit(X_train)

    train_labels = model.predict(X_train)
    test_labels = model.predict(X_test)

    train_profile = train_df[FEATURES].copy()
    train_profile["cluster"] = train_labels

    test_profile = test_df[FEATURES].copy()
    test_profile["cluster"] = test_labels

    # Cluster prevalence: compare training and held-out distributions
    for cluster in range(selected_k):
        train_fraction = np.mean(train_labels == cluster)
        test_fraction = np.mean(test_labels == cluster)

        prevalence_rows.append({
            "held_out_sequence": held_out,
            "cluster": cluster,
            "training_fraction": train_fraction,
            "held_out_fraction": test_fraction,
            "fraction_difference": test_fraction - train_fraction,
            "training_rows": len(train_df),
            "held_out_rows": len(test_df),
        })

    # Original-unit feature profiles for interpretation
    for dataset_name, profile in [
        ("training", train_profile),
        ("held_out", test_profile),
    ]:
        grouped = profile.groupby("cluster")[FEATURES].mean()

        for cluster, values in grouped.iterrows():
            row = {
                "held_out_sequence": held_out,
                "dataset": dataset_name,
                "cluster": int(cluster),
                "rows": int((profile["cluster"] == cluster).sum()),
            }
            row.update(values.to_dict())
            profile_rows.append(row)

    print(
        f"{held_out}: train={len(train_df):,}, "
        f"held-out={len(test_df):,}, "
        f"held-out cluster proportions="
        f"{np.bincount(test_labels, minlength=selected_k) / len(test_labels)}"
    )

prevalence = pd.DataFrame(prevalence_rows)
profiles = pd.DataFrame(profile_rows)

prevalence.to_csv(
    OUT / "heldout_cluster_prevalence.csv", index=False
)
profiles.to_csv(
    OUT / "heldout_cluster_feature_profiles.csv", index=False
)

print("\n" + "=" * 95)
print("HELD-OUT CLUSTER PREVALENCE")
print("=" * 95)
print(prevalence.to_string(index=False))

print("\n" + "=" * 95)
print("OUTPUTS")
print("=" * 95)
print(f"K selection: {OUT / 'k_selection_summary.csv'}")
print(f"Per-fold K metrics: {OUT / 'loso_k_selection.csv'}")
print(f"Held-out prevalence: {OUT / 'heldout_cluster_prevalence.csv'}")
print(f"Feature profiles: {OUT / 'heldout_cluster_feature_profiles.csv'}")
print("\nLOSO clustering complete.")
