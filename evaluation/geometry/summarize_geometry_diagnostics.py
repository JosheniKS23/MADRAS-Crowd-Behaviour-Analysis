
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\CV")
OUT = ROOT / "results" / "geometry_behaviour_analysis"

correlations = pd.read_csv(
    OUT / "geometry_sequence_correlations.csv"
)

distances = pd.read_csv(
    OUT / "geometry_cell_distances.csv"
)

behaviour = pd.read_csv(
    OUT / "geometry_behaviour_cell_summary.csv"
)

# ------------------------------------------------------------
# 1. Check the two potentially absent grid cells
# ------------------------------------------------------------

expected_cells = {
    (x, y)
    for x in range(10)
    for y in range(6)
}

observed_cells = set(
    zip(distances["grid_x"], distances["grid_y"])
)

missing_cells = sorted(expected_cells - observed_cells)

print("\n" + "=" * 75)
print("GRID COVERAGE")
print("=" * 75)

print("Expected grid cells:", len(expected_cells))
print("Observed grid cells:", len(observed_cells))
print("Missing grid cells:", missing_cells)

# ------------------------------------------------------------
# 2. Category-level correlation consistency
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("GEOMETRY CATEGORY CORRELATION SUMMARY")
print("=" * 75)

category_summary = (
    correlations
    .groupby(
        ["geometry_measure", "behaviour_measure"]
    )
    .agg(
        valid_sequences=("spearman_rho", "count"),
        positive_sequences=(
            "spearman_rho",
            lambda x: (x.dropna() > 0).sum()
        ),
        negative_sequences=(
            "spearman_rho",
            lambda x: (x.dropna() < 0).sum()
        ),
        median_rho=("spearman_rho", "median"),
        mean_rho=("spearman_rho", "mean")
    )
    .reset_index()
)

print(
    category_summary.round(4).to_string(index=False)
)

category_summary.to_csv(
    OUT / "geometry_category_correlation_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 3. Show the strongest and weakest category associations
# ------------------------------------------------------------

for outcome in [
    "slower_state_fraction",
    "mean_instability"
]:

    subset = correlations[
        correlations["behaviour_measure"] == outcome
    ].copy()

    print(f"\nTOP CATEGORY ASSOCIATIONS: {outcome}")

    for measure, group in subset.groupby("geometry_measure"):

        valid = group.dropna(subset=["spearman_rho"])

        if len(valid) == 0:
            continue

        median_rho = valid["spearman_rho"].median()

        print(
            f"{measure:55s} "
            f"median rho={median_rho:+.4f}, "
            f"positive={int((valid['spearman_rho'] > 0).sum())}, "
            f"negative={int((valid['spearman_rho'] < 0).sum())}"
        )

# ------------------------------------------------------------
# 4. Check how many sequence-cell observations each
#    recording contributes
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("SEQUENCE SPATIAL COVERAGE")
print("=" * 75)

coverage = (
    behaviour.groupby("sequence_id")
    .agg(
        observed_cells=("grid_x", "size"),
        test_observations=("observations", "sum"),
        mean_slower_fraction=("slower_state_fraction", "mean"),
        mean_instability=("mean_instability", "mean")
    )
    .reset_index()
)

print(coverage.round(4).to_string(index=False))

coverage.to_csv(
    OUT / "geometry_sequence_coverage.csv",
    index=False
)

print("\nDiagnostic files saved to:", OUT)
