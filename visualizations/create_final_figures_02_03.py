
from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT
    / "results"
    / "final_integrated_analysis"
    / "all_behaviour_states.csv"
)

OUTPUT_DIR = ROOT / "visualizations" / "final_publication"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FPS = 30
WINDOW_SECONDS = 10

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "figure.titlesize": 14,
    "savefig.dpi": 300
})


# ============================================================
# LOAD AND VALIDATE
# ============================================================

print("=" * 70)
print("FINAL PUBLICATION FIGURES 02 AND 03")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required = [
    "sequence_id",
    "frame",
    "grid_x",
    "grid_y",
    "state_code"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.dropna(subset=required).copy()

df["frame"] = pd.to_numeric(df["frame"], errors="raise")
df["grid_x"] = pd.to_numeric(df["grid_x"], errors="raise").astype(int)
df["grid_y"] = pd.to_numeric(df["grid_y"], errors="raise").astype(int)
df["state_code"] = pd.to_numeric(
    df["state_code"], errors="raise"
).astype(int)

if not set(df["state_code"].unique()).issubset({0, 1}):
    raise ValueError("Expected state_code values 0 and 1.")

sequences = sorted(df["sequence_id"].unique())

print("Observations:", f"{len(df):,}")
print("Sequences:", len(sequences))
print("Sequence IDs:", sequences)

print("\nState distribution:")
print(
    df["state_code"]
    .value_counts(normalize=True)
    .sort_index()
    .rename(index={
        0: "Faster, more-aligned",
        1: "Slower, less-aligned"
    })
    .mul(100)
    .round(2)
)


# ============================================================
# FIGURE 02: MULTI-SEQUENCE SPATIAL BEHAVIOUR
# ============================================================

print("\n[1/2] Creating Figure 02: Spatial behaviour maps...")

ncols = 3
nrows = math.ceil(len(sequences) / ncols)

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(13, 3.8 * nrows),
    squeeze=False
)

x_values = np.sort(df["grid_x"].unique())
y_values = np.sort(df["grid_y"].unique())

last_image = None

for ax, sequence in zip(axes.flat, sequences):

    seq = df[df["sequence_id"] == sequence]

    spatial = (
        seq.groupby(["grid_y", "grid_x"])
        .agg(
            slower_fraction=("state_code", "mean"),
            support=("state_code", "size")
        )
        .reset_index()
    )

    matrix = (
        spatial.pivot(
            index="grid_y",
            columns="grid_x",
            values="slower_fraction"
        )
        .reindex(index=y_values, columns=x_values)
    )

    image = ax.imshow(
        np.ma.masked_invalid(matrix.to_numpy()),
        origin="lower",
        aspect="equal",
        cmap="magma",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    last_image = image

    ax.set_title(
        f"{sequence}  (n={len(seq):,} region-frame observations)"
    )

    ax.set_xlabel("Grid X index")
    ax.set_ylabel("Grid Y index")

    ax.set_xticks(np.arange(len(x_values)))
    ax.set_xticklabels(x_values)

    ax.set_yticks(np.arange(len(y_values)))
    ax.set_yticklabels(y_values)

    ax.set_xlim(-0.5, len(x_values) - 0.5)
    ax.set_ylim(-0.5, len(y_values) - 0.5)

# Hide unused axes if the number of sequences is not a multiple of 3.
for ax in axes.flat[len(sequences):]:
    ax.set_visible(False)

fig.suptitle(
    "Spatial Distribution of Slower, Less-Aligned Behaviour",
    y=1.01,
    fontweight="bold"
)

cbar = fig.colorbar(
    last_image,
    ax=axes.ravel().tolist(),
    shrink=0.85,
    pad=0.025
)

cbar.set_label(
    "Fraction of regional observations assigned to slower state"
)

fig.text(
    0.5,
    0.005,
    "Each panel represents one recording. "
    "Grey cells indicate no observations.",
    ha="center",
    fontsize=9
)

fig.savefig(
    OUTPUT_DIR / "figure_02_spatial_behaviour.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "figure_02_spatial_behaviour.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 03: MULTI-SEQUENCE TEMPORAL EVOLUTION
# ============================================================

print("[2/2] Creating Figure 03: Temporal behaviour evolution...")

temporal = df.copy()

first_frames = (
    temporal.groupby("sequence_id")["frame"]
    .transform("min")
)

temporal["elapsed_seconds"] = (
    temporal["frame"] - first_frames
) / FPS

temporal["time_window_seconds"] = (
    np.floor(
        temporal["elapsed_seconds"] / WINDOW_SECONDS
    ) * WINDOW_SECONDS
)

temporal_summary = (
    temporal.groupby(
        ["sequence_id", "time_window_seconds"]
    )
    .agg(
        total_region_frames=("state_code", "size"),
        slower_fraction=("state_code", "mean")
    )
    .reset_index()
)

temporal_summary["slower_percentage"] = (
    temporal_summary["slower_fraction"] * 100
)

temporal_summary.to_csv(
    OUTPUT_DIR / "figure_03_temporal_summary.csv",
    index=False
)

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(13, 3.5 * nrows),
    squeeze=False
)

for ax, sequence in zip(axes.flat, sequences):

    seq = temporal_summary[
        temporal_summary["sequence_id"] == sequence
    ].sort_values("time_window_seconds")

    ax.plot(
        seq["time_window_seconds"],
        seq["slower_percentage"],
        marker="o",
        markersize=3,
        linewidth=1.5
    )

    ax.set_title(sequence, fontweight="bold")
    ax.set_xlabel("Elapsed time (seconds)")
    ax.set_ylabel("Slower-state observations (%)")

    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.25)

for ax in axes.flat[len(sequences):]:
    ax.set_visible(False)

fig.suptitle(
    "Temporal Evolution of Slower, Less-Aligned Behaviour",
    y=1.01,
    fontweight="bold"
)

fig.text(
    0.5,
    0.005,
    "Each point represents a 10-second window. "
    "Time is measured from the first observed frame of each recording.",
    ha="center",
    fontsize=9
)

fig.savefig(
    OUTPUT_DIR / "figure_03_temporal_evolution.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "figure_03_temporal_evolution.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# SUMMARY
# ============================================================

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    print(path.name)

print("\nFIGURES 02 AND 03 GENERATED SUCCESSFULLY.")
