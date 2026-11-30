import numpy as np
import pandas as pd

INPUT = "results/research_extensions/instability_index.csv"
OUT = "results/research_extensions"

df = pd.read_csv(INPUT)

components = [
    "index_speed_std",
    "index_mean_local_speed_variation",
    "index_regional_direction_disagreement",
    "index_mean_local_flow_coherence",
    "index_mean_focal_alignment"
]

variants = {
    "original_5_features": components,
    "without_focal_alignment": [
        c for c in components
        if c != "index_mean_focal_alignment"
    ],
    "without_flow_coherence": [
        c for c in components
        if c != "index_mean_local_flow_coherence"
    ]
}

summary = []
sequence_results = []

for name, cols in variants.items():

    index_col = f"sensitivity_{name}"
    df[index_col] = df[cols].mean(axis=1)

    print(f"\n{name}")
    print("Features:", len(cols))

    print(
        "Correlation with original:",
        round(
            df[index_col].corr(df["instability_index"]),
            4
        )
    )

    for sequence, group in df.groupby("sequence_id"):

        train = group[group["split"] == "train"]
        test = group[group["split"] == "test"]

        threshold = train[index_col].quantile(0.75)

        high_fraction = (
            test[index_col] >= threshold
        ).mean()

        sequence_results.append({
            "variant": name,
            "sequence_id": sequence,
            "train_threshold_q75": threshold,
            "test_mean": test[index_col].mean(),
            "test_median": test[index_col].median(),
            "test_high_fraction": high_fraction
        })

    test_all = df[df["split"] == "test"]

    summary.append({
        "variant": name,
        "features": len(cols),
        "overall_test_mean": test_all[index_col].mean(),
        "overall_test_median": test_all[index_col].median(),
        "overall_test_high_fraction": np.mean([
            row["test_high_fraction"]
            for row in sequence_results
            if row["variant"] == name
        ])
    })

summary_df = pd.DataFrame(summary)
sequence_df = pd.DataFrame(sequence_results)

summary_df.to_csv(
    f"{OUT}/instability_sensitivity_summary.csv",
    index=False
)

sequence_df.to_csv(
    f"{OUT}/instability_sensitivity_by_sequence.csv",
    index=False
)

print("\n========== OVERALL SENSITIVITY ==========")
print(summary_df.round(4).to_string(index=False))

print("\n========== SEQUENCE-LEVEL SENSITIVITY ==========")
print(sequence_df.round(4).to_string(index=False))

print("\nSensitivity analysis complete.")
