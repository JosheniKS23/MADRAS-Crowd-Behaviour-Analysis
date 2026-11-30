
from pathlib import Path
import numpy as np
import pandas as pd
import re

DATA_DIR = Path(r"D:\CV\Data_Madras")

TRAJECTORY_FILE = Path(
    r"D:\CV\results\movement_analysis\analysis_ready_1A.csv"
)

GEOMETRY_FILE = DATA_DIR / "Geometry.csv"

print("Loading trajectory and geometry data...")

df = pd.read_csv(TRAJECTORY_FILE)

# Use paired original global coordinates and smoothed
# local coordinates from valid observations.
valid = df[
    df["valid_smoothed_position"].astype(bool)
    & df["x_RGF"].notna()
    & df["y_RGF"].notna()
].copy()

print("\n========== COORDINATE TRANSFORMATION ==========")

# Local smoothed coordinates.
local = valid[["smooth_x", "smooth_y"]].to_numpy()

# Corresponding projected coordinates.
global_coords = valid[["x_RGF", "y_RGF"]].to_numpy()

# Fit affine transformation:
# X_global = a*x_local + b*y_local + c
# Y_global = d*x_local + e*y_local + f

design = np.column_stack([
    local,
    np.ones(len(local))
])

coefficients, _, _, _ = np.linalg.lstsq(
    design,
    global_coords,
    rcond=None
)

predicted = design @ coefficients

residuals = global_coords - predicted
errors = np.linalg.norm(residuals, axis=1)

print("\nAffine transformation coefficients:")
print(coefficients)

print("\nTransformation equation:")
print(
    f"X_RGF = {coefficients[0,0]:.6f} * x "
    f"+ {coefficients[1,0]:.6f} * y "
    f"+ {coefficients[2,0]:.6f}"
)
print(
    f"Y_RGF = {coefficients[0,1]:.6f} * x "
    f"+ {coefficients[1,1]:.6f} * y "
    f"+ {coefficients[2,1]:.6f}"
)

print("\nTransformation residual error (metres):")
print("Mean:", errors.mean())
print("Median:", np.median(errors))
print("95th percentile:", np.percentile(errors, 95))
print("Maximum:", errors.max())

# --------------------------------------------------
# Parse WKT coordinates correctly.
# Geometry entries appear to be 3D polygons.
# Extract X and Y from each coordinate tuple,
# ignoring the third (Z) coordinate.
# --------------------------------------------------

print("\n========== GEOMETRY COORDINATES ==========")

geometry = pd.read_csv(GEOMETRY_FILE)

all_x = []
all_y = []

for wkt in geometry["WKT"].dropna():

    # Remove geometry type prefix and retain
    # the coordinate portion.
    text = str(wkt)

    first_bracket = text.find("(")

    if first_bracket == -1:
        continue

    coordinate_text = text[first_bracket:]

    # Split into coordinate tuples.
    tuples = coordinate_text.split(",")

    for item in tuples:
        values = re.findall(
            r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?",
            item
        )

        if len(values) >= 2:
            all_x.append(float(values[0]))
            all_y.append(float(values[1]))

all_x = np.asarray(all_x)
all_y = np.asarray(all_y)

print("Geometry coordinate pairs:", len(all_x))
print("Geometry X bounds:", all_x.min(), all_x.max())
print("Geometry Y bounds:", all_y.min(), all_y.max())

# --------------------------------------------------
# Compare trajectory and geometry in global CRS.
# --------------------------------------------------

print("\n========== SPATIAL OVERLAP CHECK ==========")

tx_min = global_coords[:, 0].min()
tx_max = global_coords[:, 0].max()

ty_min = global_coords[:, 1].min()
ty_max = global_coords[:, 1].max()

gx_min, gx_max = all_x.min(), all_x.max()
gy_min, gy_max = all_y.min(), all_y.max()

print("Trajectory global X:", tx_min, tx_max)
print("Trajectory global Y:", ty_min, ty_max)

print("Geometry X:", gx_min, gx_max)
print("Geometry Y:", gy_min, gy_max)

overlap_x = max(
    0, min(tx_max, gx_max) - max(tx_min, gx_min)
)

overlap_y = max(
    0, min(ty_max, gy_max) - max(ty_min, gy_min)
)

print("X overlap (m):", overlap_x)
print("Y overlap (m):", overlap_y)

# --------------------------------------------------
# Save transformation for reproducibility.
# --------------------------------------------------

np.save(
    DATA_DIR / "local_to_RGF_affine_coefficients.npy",
    coefficients
)

print("\nTransformation coefficients saved.")
print("Coordinate verification completed.")
