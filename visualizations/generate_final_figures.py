
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "visualizations" / "final_publication"
OUTPUT.mkdir(parents=True, exist_ok=True)

MAIN = RESULTS / "final_integrated_analysis"
LOSO = RESULTS / "loso_instability_transfer"
GEOMETRY = RESULTS / "geometry_behaviour_analysis"

DPI = 300

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": DPI,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================
# HELPERS
# ============================================================

generated = []
skipped = []


def save_figure(fig, filename):
    path = OUTPUT / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(path.name)
    print(f"[SAVED] {path}")


def load_csv(path, required=True):
    if not path.exists():
        message = f"Missing input: {path}"
        if required:
            raise FileNotFoundError(message)
        skipped.append(message)
        print(f"[SKIPPED] {message}")
        return None

    return pd.read_csv(path)


def find_csv(filename):
    matches = list(RESULTS.rglob(filename))
    return matches[0] if matches else None


def find_csv_by_keywords(keywords):
    matches = []
    for path in RESULTS.rglob("*.csv"):
        name = path.name.lower()
        if all(word.lower() in name for word in keywords):
            matches.append(path)
    return matches[0] if matches else None


def first_existing_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def require_columns(df, columns, description):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{description}: missing columns {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def finish_optional_figure(function, label):
    try:
        function()
    except Exception as exc:
        message = f"{label}: {type(exc).__name__}: {exc}"
        skipped.append(message)
        print(f"[SKIPPED] {message}")


# ============================================================
# LOAD CORE DATA
# ============================================================

print("\nLoading core experiment results...")

states = load_csv(MAIN / "all_behaviour_states.csv")
distribution = load_csv(MAIN / "behaviour_state_distribution.csv")
transitions = load_csv(
    MAIN / "transition_probabilities.csv"
)
aggregate = load_csv(MAIN / "forecasting_aggregate_results.csv")
per_sequence = load_csv(
    MAIN / "forecasting_per_sequence_results.csv"
)

loso_summary = load_csv(LOSO / "loso_fold_summary.csv")
loso_events = load_csv(
    LOSO / "loso_heldout_events.csv",
    required=False
)

print("Core data loaded successfully.")


# ============================================================
# FIGURE 1 — METHODOLOGY PIPELINE
# ============================================================

def figure_01_methodology():
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    boxes = [
        (0.3, 2.0, 1.8, 1.15, "MADRAS\ntrajectories"),
        (2.4, 2.0, 1.8, 1.15, "Preprocessing\nand validation"),
        (4.5, 2.0, 1.8, 1.15, "Multiscale\nfeature extraction"),
        (6.6, 2.0, 1.8, 1.15, "Unsupervised\nstate discovery"),
        (8.7, 2.0, 1.8, 1.15, "Temporal\nforecasting"),
        (10.8, 2.0, 1.8, 1.15, "Instability\nestimation"),
        (12.9, 2.0, 1.8, 1.15, "LOSO proxy\nwarning evaluation"),
    ]

    for x, y, w, h, label in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08",
            linewidth=1.3,
            edgecolor="#34495e",
            facecolor="#edf3f8"
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2, y + h / 2, label,
            ha="center", va="center",
            fontsize=9, weight="bold"
        )

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i + 1][0]
        arrow = FancyArrowPatch(
            (x1 + 0.03, 2.58),
            (x2 - 0.03, 2.58),
            arrowstyle="->",
            mutation_scale=13,
            linewidth=1.2,
            color="#34495e"
        )
        ax.add_patch(arrow)

    ax.text(
        7.5, 3.85,
        "Multiscale Unsupervised Crowd Behaviour Analysis Framework",
        ha="center", va="center",
        fontsize=15, weight="bold"
    )

    ax.text(
        7.5, 0.85,
        "Trajectory-based analysis | Spatial and temporal modelling | "
        "Cross-sequence evaluation",
        ha="center", fontsize=10, color="#444444"
    )

    ax.text(
        12.9, 1.35,
        "Proxy-defined episodes;\nnot ground-truth bottlenecks",
        ha="center", fontsize=8, color="#9b3a32"
    )

    save_figure(fig, "figure_01_methodology.png")


# ============================================================
# FIGURE 2 — SPATIAL BEHAVIOUR STATES
# ============================================================

def figure_02_spatial_states():
    require_columns(
        states,
        ["grid_x", "grid_y", "state_code"],
        "Behaviour-state data"
    )

    spatial = (
        states.groupby(["grid_x", "grid_y"])
        .agg(
            observations=("state_code", "size"),
            slower_fraction=("state_code", "mean")
        )
        .reset_index()
    )

    pivot = spatial.pivot(
        index="grid_y",
        columns="grid_x",
        values="slower_fraction"
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))

    image = ax.imshow(
        pivot.values,
        origin="lower",
        aspect="equal",
        cmap="RdYlBu_r",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        "Spatial prevalence of slower, less-aligned behaviour",
        weight="bold"
    )
    ax.set_xlabel("Grid X")
    ax.set_ylabel("Grid Y")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Slower-state fraction")

    ax.set_xticks(
        np.arange(-0.5, len(pivot.columns), 1),
        minor=True
    )
    ax.set_yticks(
        np.arange(-0.5, len(pivot.index), 1),
        minor=True
    )
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)

    save_figure(fig, "figure_02_spatial_states.png")


# ============================================================
# FIGURE 3 — TEMPORAL EVOLUTION
# ============================================================

def figure_03_temporal_evolution():
    require_columns(
        states,
        ["sequence_id", "frame", "state_code"],
        "Behaviour-state data"
    )

    temporal = states.copy()
    temporal["time_seconds"] = (
        (temporal["frame"] // 300) * 10
    )

    summary = (
        temporal.groupby(["sequence_id", "time_seconds"])
        .agg(
            total=("state_code", "size"),
            slower=("state_code", "sum")
        )
        .reset_index()
    )

    summary["slower_fraction"] = (
        summary["slower"] / summary["total"]
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    for sequence, group in summary.groupby("sequence_id"):
        ax.plot(
            group["time_seconds"],
            group["slower_fraction"],
            marker="o",
            markersize=2.5,
            linewidth=1.2,
            label=sequence
        )

    ax.set_title(
        "Temporal evolution of slower, less-aligned behaviour",
        weight="bold"
    )
    ax.set_xlabel("Elapsed time (seconds)")
    ax.set_ylabel("Slower-state fraction")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(
        title="Recording",
        ncol=3,
        frameon=False
    )

    save_figure(fig, "figure_03_temporal_evolution.png")


# ============================================================
# FIGURE 4 — TRANSITION MATRIX
# ============================================================

def figure_04_transition_matrix():
    matrix = pd.read_csv(
        MAIN / "transition_probabilities.csv",
        index_col=0
    )

    values = matrix.to_numpy(dtype=float)

    if values.shape != (2, 2):
        raise ValueError(
            f"Expected a 2x2 transition matrix, got {values.shape}"
        )

    labels = [
        "Faster, more-aligned",
        "Slower, less-aligned"
    ]

    fig, ax = plt.subplots(figsize=(7, 5.5))

    image = ax.imshow(
        values,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_yticklabels(labels)

    ax.set_xlabel("Next state")
    ax.set_ylabel("Current state")
    ax.set_title(
        "One-frame behavioural state transition probabilities",
        weight="bold"
    )

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{values[i, j]:.4f}",
                ha="center", va="center",
                fontsize=13, weight="bold",
                color="white" if values[i, j] > 0.55 else "black"
            )

    fig.colorbar(image, ax=ax, label="Transition probability")

    save_figure(fig, "figure_04_transition_matrix.png")


# ============================================================
# FIGURE 5 — FORECASTING PERFORMANCE
# ============================================================

def figure_05_forecasting_performance():
    require_columns(
        aggregate,
        ["horizon_seconds", "model", "balanced_accuracy", "macro_f1"],
        "Forecasting aggregate results"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    metrics = [
        ("balanced_accuracy", "Balanced accuracy"),
        ("macro_f1", "Macro F1")
    ]

    for ax, (metric, title) in zip(axes, metrics):
        for model, group in aggregate.groupby("model"):
            group = group.sort_values("horizon_seconds")
            ax.plot(
                group["horizon_seconds"],
                group[metric],
                marker="o",
                linewidth=2,
                label=model
            )

        ax.set_title(title, weight="bold")
        ax.set_xlabel("Forecast horizon (seconds)")
        ax.set_ylabel(title)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)

    axes[1].legend(title="Model", frameon=False)
    fig.suptitle(
        "Temporal forecasting performance across prediction horizons",
        fontsize=14, weight="bold"
    )
    fig.tight_layout()

    save_figure(fig, "figure_05_forecasting_performance.png")


# ============================================================
# FIGURE 6 — LOSO EVALUATION
# ============================================================

def figure_06_loso_evaluation():
    require_columns(
        loso_summary,
        [
            "heldout_sequence",
            "event_warning_detection_rate",
            "warning_precision"
        ],
        "LOSO fold summary"
    )

    plot_data = loso_summary.sort_values("heldout_sequence")

    x = np.arange(len(plot_data))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.bar(
        x - width / 2,
        plot_data["event_warning_detection_rate"],
        width,
        label="Event warning detection"
    )

    ax.bar(
        x + width / 2,
        plot_data["warning_precision"],
        width,
        label="Warning precision*"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(plot_data["heldout_sequence"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Held-out recording")
    ax.set_ylabel("Rate")
    ax.set_title(
        "Cross-sequence early-warning performance (LOSO)",
        weight="bold"
    )
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value:.0%}")
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    fig.text(
        0.5, -0.02,
        "*Warning precision is the matched fraction of eligible warning "
        "episodes under one-to-one matching.",
        ha="center", fontsize=8
    )

    fig.tight_layout()
    save_figure(fig, "figure_06_loso_evaluation.png")


# ============================================================
# FIGURE 7 — WARNING LEAD-TIME DISTRIBUTION
# ============================================================

def figure_07_lead_time_distribution():
    if loso_events is None:
        raise FileNotFoundError("LOSO event-level CSV is unavailable.")

    require_columns(
        loso_events,
        ["lead_time_seconds"],
        "LOSO event records"
    )

    lead = pd.to_numeric(
        loso_events["lead_time_seconds"],
        errors="coerce"
    ).dropna()

    if lead.empty:
        raise ValueError("No matched-event lead times found.")

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.hist(
        lead,
        bins=15,
        edgecolor="black",
        alpha=0.8
    )

    mean_value = lead.mean()
    median_value = lead.median()

    ax.axvline(
        mean_value,
        linestyle="--",
        linewidth=2,
        label=f"Mean = {mean_value:.3f} s"
    )
    ax.axvline(
        median_value,
        linestyle=":",
        linewidth=2,
        label=f"Median = {median_value:.3f} s"
    )

    ax.set_title(
        "Lead-time distribution of matched warnings",
        weight="bold"
    )
    ax.set_xlabel("Warning lead time (seconds)")
    ax.set_ylabel("Number of matched proxy events")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    save_figure(fig, "figure_07_lead_time_distribution.png")


# ============================================================
# SUPPLEMENTARY S1 — INSTABILITY INDEX MAP
# ============================================================

def supplementary_01_instability_map():
    path = find_csv("instability_index.csv")
    if path is None:
        raise FileNotFoundError(
            "Could not locate instability_index.csv under results."
        )

    df = pd.read_csv(path)

    value_col = first_existing_column(
        df,
        ["instability_index", "instability_score"]
    )

    require_columns(
        df,
        ["grid_x", "grid_y"],
        "Instability index data"
    )

    if value_col is None:
        raise ValueError(
            f"No instability score column found in {path}. "
            f"Columns: {list(df.columns)}"
        )

    summary = (
        df.groupby(["grid_x", "grid_y"])[value_col]
        .mean()
        .reset_index()
    )

    pivot = summary.pivot(
        index="grid_y",
        columns="grid_x",
        values=value_col
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))

    image = ax.imshow(
        pivot.values,
        origin="lower",
        aspect="equal",
        cmap="magma"
    )

    ax.set_title(
        "Spatial distribution of the composite instability index",
        weight="bold"
    )
    ax.set_xlabel("Grid X")
    ax.set_ylabel("Grid Y")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    fig.colorbar(image, ax=ax, label="Mean instability index")

    save_figure(fig, "supplementary_01_instability_map.png")


# ============================================================
# SUPPLEMENTARY S2 — GEOMETRY ANALYSIS
# ============================================================

def supplementary_02_geometry_analysis():
    path = GEOMETRY / "geometry_distance_band_summary.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Geometry distance-band summary not found: {path}"
        )

    df = pd.read_csv(path)

    band_col = first_existing_column(
        df,
        ["distance_band", "geometry_distance_band", "distance_category"]
    )
    slower_col = first_existing_column(
        df,
        ["mean_slower_state_fraction", "slower_state_fraction"]
    )
    instability_col = first_existing_column(
        df,
        ["mean_instability", "mean_instability_index", "instability_index"]
    )

    if band_col is None or slower_col is None or instability_col is None:
        raise ValueError(
            "Could not identify distance-band, slower-state and "
            f"instability columns. Available: {list(df.columns)}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(
        df[band_col].astype(str),
        df[slower_col]
    )
    axes[0].set_title("Slower-state fraction")
    axes[0].set_xlabel("Distance to nearest geometry")
    axes[0].set_ylabel("Mean slower-state fraction")
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].bar(
        df[band_col].astype(str),
        df[instability_col]
    )
    axes[1].set_title("Instability index")
    axes[1].set_xlabel("Distance to nearest geometry")
    axes[1].set_ylabel("Mean instability index")
    axes[1].tick_params(axis="x", rotation=25)

    fig.suptitle(
        "Exploratory association between geometry proximity "
        "and crowd behaviour",
        fontsize=13, weight="bold"
    )
    fig.tight_layout()

    save_figure(fig, "supplementary_02_geometry_analysis.png")


# ============================================================
# SUPPLEMENTARY S3 — INSTABILITY SENSITIVITY
# ============================================================

def supplementary_03_sensitivity():
    candidates = []

    for path in RESULTS.rglob("*.csv"):
        name = path.name.lower()
        if "sensitiv" in name or "ablation" in name:
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            "No sensitivity or ablation CSV found under results."
        )

    selected = None
    selected_df = None

    for path in candidates:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue

        columns = {c.lower() for c in df.columns}

        has_variant = any(
            c in columns for c in ["variant", "configuration", "experiment"]
        )
        has_score = any(
            c in columns for c in [
                "correlation_with_original",
                "correlation",
                "index_correlation"
            ]
        )

        if has_variant and has_score:
            selected = path
            selected_df = df
            break

    if selected_df is None:
        raise ValueError(
            "Found sensitivity CSVs, but none contained a recognised "
            "variant and correlation column. Files: "
            + ", ".join(p.name for p in candidates)
        )

    variant_col = first_existing_column(
        selected_df,
        ["variant", "configuration", "experiment"]
    )
    score_col = first_existing_column(
        selected_df,
        [
            "correlation_with_original",
            "correlation",
            "index_correlation"
        ]
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    labels = selected_df[variant_col].astype(str)
    values = pd.to_numeric(
        selected_df[score_col],
        errors="coerce"
    )

    ax.bar(labels, values)
    ax.axhline(1.0, linestyle="--", linewidth=1, color="gray")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Correlation with original index")
    ax.set_title(
        "Sensitivity of the instability index to component removal",
        weight="bold"
    )
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, "supplementary_03_sensitivity.png")


# ============================================================
# GENERATE ALL FIGURES
# ============================================================

print("\n" + "=" * 65)
print("GENERATING FINAL PUBLICATION FIGURES")
print("=" * 65)

core_figures = [
    (figure_01_methodology, "Figure 1: Methodology"),
    (figure_02_spatial_states, "Figure 2: Spatial states"),
    (figure_03_temporal_evolution, "Figure 3: Temporal evolution"),
    (figure_04_transition_matrix, "Figure 4: Transition matrix"),
    (figure_05_forecasting_performance, "Figure 5: Forecasting"),
    (figure_06_loso_evaluation, "Figure 6: LOSO evaluation"),
    (figure_07_lead_time_distribution, "Figure 7: Lead time"),
]

for function, label in core_figures:
    try:
        function()
    except Exception as exc:
        message = f"{label}: {type(exc).__name__}: {exc}"
        skipped.append(message)
        print(f"[FAILED] {message}")

supplementary_figures = [
    (supplementary_01_instability_map, "Supplementary S1"),
    (supplementary_02_geometry_analysis, "Supplementary S2"),
    (supplementary_03_sensitivity, "Supplementary S3"),
]

for function, label in supplementary_figures:
    finish_optional_figure(function, label)


# ============================================================
# FINAL REPORT
# ============================================================

report_path = OUTPUT / "figure_generation_report.txt"

with report_path.open("w", encoding="utf-8") as f:
    f.write("FINAL FIGURE GENERATION REPORT\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Generated PNG figures: {len(generated)}\n")
    for name in generated:
        f.write(f"  [OK] {name}\n")

    f.write(f"\nSkipped/failed figures: {len(skipped)}\n")
    for message in skipped:
        f.write(f"  [CHECK] {message}\n")

    f.write("\nOutput directory:\n")
    f.write(str(OUTPUT) + "\n")

print("\n" + "=" * 65)
print("FINAL GENERATION SUMMARY")
print("=" * 65)

print(f"\nGenerated: {len(generated)}")
for name in generated:
    print(f"  [OK] {name}")

print(f"\nSkipped/failed: {len(skipped)}")
for message in skipped:
    print(f"  [CHECK] {message}")

print(f"\nOutput folder: {OUTPUT}")
print(f"Report: {report_path}")
