import pandas as pd

path = "results/research_extensions/instability_index.csv"
df = pd.read_csv(path)

components = [
    "index_speed_std",
    "index_mean_local_speed_variation",
    "index_regional_direction_disagreement",
    "index_mean_local_flow_coherence",
    "index_mean_focal_alignment"
]

print("\nCOMPONENT SUMMARY")
print(df[components].describe().round(4))

print("\nCOMPONENT CORRELATIONS")
print(df[components].corr().round(3))

print("\nCORRELATION WITH COMPOSITE INDEX")
print(
    df[components + ["instability_index"]]
    .corr()["instability_index"]
    .sort_values(ascending=False)
    .round(3)
)

print("\nINDEX DISTRIBUTION BY SPLIT")
print(
    df.groupby(["sequence_id", "split"])["instability_index"]
    .agg(["mean", "median", "std"])
    .round(4)
)
