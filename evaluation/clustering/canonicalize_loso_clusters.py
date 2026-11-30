
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"D:\CV\results\cross_sequence_clustering")

profiles = pd.read_csv(
    ROOT / "heldout_cluster_feature_profiles.csv"
)

features_and_signs = {
    "mean_speed": -1,
    "regional_mean_flow_speed": -1,
    "regional_direction_disagreement": 1,
    "mean_local_flow_coherence": -1,
    "mean_focal_alignment": -1,
}

results = []

for sequence in sorted(profiles["held_out_sequence"].unique()):

    fold = profiles[
        profiles["held_out_sequence"] == sequence
    ]

    train = fold[fold["dataset"] == "training"].copy()
    heldout = fold[fold["dataset"] == "held_out"].copy()

    if len(train) != 2 or len(heldout) != 2:
        print(f"Skipping unexpected cluster count: {sequence}")
        continue

    # Calculate a relative disorganisation score from
    # training cluster profiles only.
    scores = pd.Series(0.0, index=train.index)

    for feature, sign in features_and_signs.items():

        values = train[feature].astype(float)
        spread = values.std(ddof=0)

        if spread > 1e-12:
            z = (values - values.mean()) / spread
            scores += sign * z

    train["disorganisation_score"] = scores

    # Higher score = slower and less coordinated pattern.
    slow_cluster = int(
        train.loc[scores.idxmax(), "cluster"]
    )

    for _, row in heldout.iterrows():

        original_cluster = int(row["cluster"])

        canonical_state = (
            "slower_less_aligned"
            if original_cluster == slow_cluster
            else "faster_more_aligned"
        )

        results.append({
            "sequence_id": sequence,
            "original_cluster": original_cluster,
            "canonical_state": canonical_state,
            "observations": int(row["rows"]),
            "fraction": float(row["rows"] / heldout["rows"].sum()),
            "mean_speed": row["mean_speed"],
            "regional_mean_flow_speed":
                row["regional_mean_flow_speed"],
            "direction_disagreement":
                row["regional_direction_disagreement"],
            "flow_coherence":
                row["mean_local_flow_coherence"],
            "focal_alignment":
                row["mean_focal_alignment"],
        })

result = pd.DataFrame(results)

result.to_csv(
    ROOT / "canonical_heldout_profiles.csv",
    index=False
)

summary = result.pivot(
    index="sequence_id",
    columns="canonical_state",
    values="fraction"
).reset_index()

summary.to_csv(
    ROOT / "canonical_heldout_prevalence.csv",
    index=False
)

print("\nCANONICAL HELD-OUT BEHAVIOUR PROPORTIONS")
print(summary.round(4).to_string(index=False))

print("\nCANONICAL FEATURE PROFILES")
print(
    result.groupby("canonical_state")[
        ["mean_speed", "regional_mean_flow_speed",
         "direction_disagreement", "flow_coherence",
         "focal_alignment"]
    ].mean().round(4)
)

print("\nSaved canonicalised results.")
