
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT
    / "results"
    / "research_extensions"
    / "instability_sensitivity_summary.csv"
)

OUTPUT_DIR = ROOT / "visualizations" / "final_publication"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "supplementary_03_sensitivity.png"

df = pd.read_csv(INPUT)

required = {
    "variant",
    "features",
    "overall_test_mean",
    "overall_test_median",
    "overall_test_high_fraction",
}

missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

# Keep a consistent, meaningful comparison order.
order = [
    "original_5_features",
    "without_focal_alignment",
    "without_flow_coherence",
]

df = df.set_index("variant")

if not all(name in df.index for name in order):
    raise ValueError("One or more expected sensitivity variants are missing.")

df = df.loc[order].reset_index()

labels = [
    "Original (5 features)",
    "Without focal alignment",
    "Without flow coherence",
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metrics = [
    ("overall_test_mean", "Mean instability index", "mean"),
    ("overall_test_median", "Median instability index", "median"),
    ("overall_test_high_fraction", "High-instability fraction", "fraction"),
]

for ax, (column, title, metric_type) in zip(axes, metrics):
    values = df[column].astype(float).tolist()
    positions = range(len(labels))

    bars = ax.barh(positions, values, height=0.58)

    ax.set_yticks(list(positions))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    maximum = max(values) if values else 0
    ax.set_xlim(0, maximum * 1.30 if maximum > 0 else 1)

    for bar, value in zip(bars, values):
        if metric_type == "fraction":
            annotation = f"{value:.1%}"
        else:
            annotation = f"{value:.4f}"

        ax.text(
            value + maximum * 0.025,
            bar.get_y() + bar.get_height() / 2,
            annotation,
            va="center",
            fontsize=9,
        )

    ax.set_xlabel(
        "Proportion" if metric_type == "fraction" else "Index value"
    )

fig.suptitle(
    "Sensitivity of the Instability Index to Feature Removal",
    fontsize=14,
    fontweight="bold",
)

fig.text(
    0.5,
    0.015,
    "Each reduced variant removes one component from the original five-feature index. "
    "High-instability fraction is the reported mean across nine sequences.",
    ha="center",
    fontsize=8,
)

fig.tight_layout(rect=[0, 0.07, 1, 0.91])

fig.savefig(
    OUTPUT,
    dpi=300,
    bbox_inches="tight",
    format="png",
)

plt.close(fig)

print("S3 generated successfully:")
print(OUTPUT)
print("\nValues plotted:")
print(df.to_string(index=False))
