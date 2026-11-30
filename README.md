# MADRAS: Multiscale Crowd Behaviour Discovery and State-Transition Forecasting

An unsupervised learning pipeline for discovering collective crowd behaviour patterns, analysing their temporal transitions, and evaluating short-term behaviour-state forecasting across multiple crowd-video sequences.

## Overview

Understanding collective crowd behaviour is important for studying pedestrian movement, crowd interactions, and potential congestion patterns. This project develops a multiscale analytical pipeline using pedestrian trajectory data from the **MADRAS dataset**.

The framework combines individual movement characteristics, local pedestrian interactions, and regional crowd-level features to discover recurring behavioural states. It further investigates temporal state transitions, evaluates future-state forecasting, and explores the relationship between behavioural instability and proxy-defined congestion-like events.

The project is primarily an **unsupervised crowd behaviour discovery and offline state-forecasting study**. Its early-warning component is exploratory and should not be interpreted as a validated crowd-danger or bottleneck prediction system.

## Objectives

- Analyse pedestrian trajectories and movement characteristics.
- Extract individual, local-interaction, and regional crowd features.
- Discover recurring collective behavioural states using unsupervised clustering.
- Examine behavioural consistency across multiple sequences.
- Analyse temporal transitions between discovered states.
- Forecast future behavioural states at multiple time horizons.
- Compare forecasting models against a persistence baseline.
- Explore behavioural instability, spatial associations, and proxy-based early-warning performance.

## Dataset

**MADRAS – Multi-Agent Dynamic Real-World Analysis of Situations**

- Dataset source: [MADRAS on Zenodo](https://zenodo.org/records/13830435)
- Sequences analysed: 9 TopView sequences.
- Data type: Pedestrian trajectory observations.
- Input information includes pedestrian identities, positions, and frame/timestamp information.

The dataset is not included in this repository. Download it from Zenodo and organise the required sequence files according to the project scripts.

## Methodology

The pipeline follows these major stages:

1. **Trajectory analysis and preprocessing**
   - Inspect trajectory continuity and data quality.
   - Analyse displacement, speed, heading, and acceleration.
   - Smooth trajectories and derive movement features.

2. **Multiscale feature extraction**
   - Individual movement characteristics.
   - Local pedestrian interaction features.
   - Regional crowd-level features using a spatial grid.

3. **Unsupervised behaviour discovery**
   - Standardise behavioural features.
   - Apply clustering to identify recurring collective states.
   - Examine cluster profiles and behavioural distributions.

4. **Cross-sequence analysis**
   - Perform leave-one-sequence-out (LOSO) behavioural analysis.
   - Canonicalise cluster labels using training-sequence profiles.
   - Examine behavioural consistency across held-out sequences.

5. **Temporal transition and forecasting**
   - Analyse transitions between behavioural states.
   - Forecast future states at multiple frame horizons.
   - Compare Logistic Regression and Random Forest against persistence.

6. **Research extensions**
   - Construct a composite behavioural instability index.
   - Perform feature-removal sensitivity analysis.
   - Explore spatial relationships between neighbouring regions.
   - Evaluate exploratory proxy-based early-warning performance.

## System Architecture

```text
             MADRAS Trajectory Dataset
                       |
                       v
          Trajectory Inspection & Preprocessing
                       |
                       v
             Movement Feature Extraction
                       |
                       v
          Multiscale Feature Engineering
             /          |           \\
            /           |            \\
     Individual      Local          Regional
      Movement     Interactions      Features
            \\           |            /
             \\          |           /
                       v
             Unsupervised Clustering
                       |
                       v
          Cross-Sequence Behaviour Analysis
                       |
                       v
          Behaviour-State Canonicalisation
                       |
              +--------+---------+
              |                  |
              v                  v
       State Transitions    State Forecasting
                                 |
                         LR / Random Forest
                         / Persistence Baseline
              |                  |
              +--------+---------+
                       |
                       v
             Exploratory Extensions
                       |
          +------------+-------------+
          |            |             |
       Instability   Spatial      Proxy-Based
        Analysis   Association   Early Warning
```

## Behavioural States

The final integrated analysis uses two canonical behavioural labels:

| State | Interpretation |
|---|---|
| `faster_more_aligned` | Regions exhibiting relatively higher movement speed and stronger directional alignment. |
| `slower_less_aligned` | Regions exhibiting relatively lower movement speed and weaker directional alignment. |

These labels describe relative patterns in the extracted features. The `slower_less_aligned` state is **not automatically equivalent to congestion, instability, or danger**.

## Key Results

### Dataset and feature engineering

- 9 TopView sequences analysed.
- 513,725 collective regional observations.
- 24 columns in the consolidated collective feature dataset.
- 41,018 unique sequence-frame combinations.
- A 1 m × 1 m spatial grid was used for regional aggregation.

### Behaviour discovery

Two canonical behavioural profiles were identified:

- `faster_more_aligned`
- `slower_less_aligned`

The profiles differed in movement speed, regional flow speed, direction disagreement, local flow coherence, and focal alignment.

### Temporal forecasting

Forecasting was evaluated at 1, 5, 15, and 30 frames, corresponding to nominal horizons of approximately 0.033, 0.167, 0.5, and 1.0 seconds at 30 FPS.

Logistic Regression and Random Forest were compared with a persistence baseline using accuracy, balanced accuracy, and macro-F1.

The results indicate that behavioural states can exhibit short-term temporal predictability. However, the persistence baseline is strong, and the evaluation should be interpreted in the context of the preprocessing limitations described below.

### Exploratory early-warning analysis

The LOSO early-warning evaluation used proxy-defined congestion-like events rather than independently annotated bottleneck events.

Key pooled results:

| Metric | Result |
|---|---:|
| Proxy-defined events | 775 |
| Events with matched warnings | 156 |
| Event detection rate | 20.13% |
| Eligible warnings | 1,718 |
| Matched warnings | 156 |
| Warning precision under one-to-one matching | 9.08% |
| Mean warning lead time | 0.299 s |
| Median warning lead time | 0.233 s |

These results indicate limited warning coverage and precision. They do not establish real-world bottleneck or danger prediction capability.

## Repository Structure

```text
MADRAS-Crowd-Behaviour-Analysis/
│
├── preprocessing/
│   ├── analyze_movement_multi.py
│   └── preprocess_motion_multi.py
│
├── features/
│   ├── extract_local_features_multi.py
│   └── extract_regional_features_multi.py
│
├── behaviour_discovery/
│   └── [Behaviour discovery and clustering scripts]
│
├── evaluation/
│   ├── run_final_integrated_analysis.py
│   ├── canonicalize_loso_clusters.py
│   ├── run_multiscale_ablation.py
│   ├── validate_multisequence_features.py
│   ├── inspect_all_topview_sequences.py
│   ├── run_multisequence_geometry_analysis.py
│   ├── run_research_extensions.py
│   ├── run_loso_instability_transfer.py
│   ├── run_instability_sensitivity.py
│   ├── run_spatial_matched_analysis.py
│   └── run_spatial_block_matched.py
│
├── results/
│   └── [Selected experimental outputs and visualisations]
│
├── README.md
└── requirements.txt
```

*The structure above highlights the principal project components. Refer to the actual repository for the complete file inventory.*

## Technologies Used

- **Programming:** Python
- **Data processing:** NumPy, Pandas
- **Machine learning:** Scikit-learn
- **Trajectory and spatial analysis:** SciPy
- **Visualisation:** Matplotlib, Seaborn
- **Development:** Jupyter Notebook, Python virtual environments, Git

## Installation

Clone the repository:

```bash
git clone https://github.com/JosheniKS23/MADRAS-Crowd-Behaviour-Analysis.git
cd MADRAS-Crowd-Behaviour-Analysis
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the MADRAS dataset from [Zenodo](https://zenodo.org/records/13830435) and place the required trajectory and geometry files in the directory structure expected by the scripts.

**Note:** Some scripts currently use project-specific paths. Update their input and output paths to match your local dataset and repository organisation before execution.

## Execution Order

For a typical end-to-end workflow:

1. Inspect the dataset and trajectory quality.
2. Run trajectory movement analysis.
3. Perform trajectory preprocessing and smoothing.
4. Extract local interaction features.
5. Extract regional collective features.
6. Validate consolidated multisequence features.
7. Run behaviour discovery and cross-sequence clustering.
8. Canonicalise the held-out cluster labels.
9. Run integrated state-transition and forecasting analysis.
10. Execute the exploratory instability, spatial, and early-warning evaluations.

The scripts may depend on intermediate CSV files generated by earlier stages. Follow their configured input and output paths when executing them.

## Limitations

- The study uses trajectory-derived behavioural patterns rather than independently annotated crowd-danger labels.
- The two behavioural states are relative feature-based clusters, not established psychological or safety categories.
- Centred Savitzky–Golay smoothing is applied before chronological train-test splitting. Consequently, future trajectory samples can influence features used in forecasting. The current forecasting evaluation is therefore offline and not strictly causal.
- Proxy congestion-like events are threshold-defined and are not independently verified bottleneck events.
- Early-warning performance is limited and requires further investigation.
- Spatial and geometry associations are observational and do not establish causality.
- Real-time deployment and operational safety performance have not been validated.

## Future Work

- Implement strictly causal trajectory smoothing and feature extraction.
- Evaluate forecasting under leakage-controlled temporal splits.
- Improve behavioural-state validation using independent annotations.
- Investigate alternative clustering and multiscale representation methods.
- Improve early-warning coverage and precision.
- Validate against independently annotated congestion and bottleneck events.
- Explore real-time processing and deployment after rigorous validation.

## Research Scope

This project investigates how multiscale trajectory features can support unsupervised discovery of collective crowd behaviour and short-term behavioural-state forecasting.

Its exploratory instability and proxy-event analyses provide additional directions for research, but further causal evaluation, independent ground-truth validation, and prospective testing are necessary before making operational safety claims.

---

**Dataset:** [MADRAS – Zenodo](https://zenodo.org/records/13830435)  
**Repository:** [MADRAS Crowd Behaviour Analysis](https://github.com/JosheniKS23/MADRAS-Crowd-Behaviour-Analysis)
