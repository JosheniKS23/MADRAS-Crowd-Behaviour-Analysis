from pathlib import Path
import pandas as pd
import numpy as np

out = Path(r"D:\CV\results\loso_instability_transfer")

events = pd.read_csv(out / "loso_heldout_events.csv")
alerts = pd.read_csv(out / "loso_heldout_warning_episodes.csv")
summary = pd.read_csv(out / "loso_fold_summary.csv")

matched = events[events["warning_detected"] == True].copy()

print("=" * 75)
print("ONE-TO-ONE MATCHING VERIFICATION")
print("=" * 75)

# IDs only need to be unique within their held-out sequence.
duplicate_assignments = matched.duplicated(
    subset=["sequence_id", "matched_warning_id"]
).sum()

print("Matched events:", len(matched))
print("Unique sequence-warning pairs:",
      matched[["sequence_id", "matched_warning_id"]].drop_duplicates().shape[0])
print("Duplicate assignments within sequences:", duplicate_assignments)

# Check each matched warning exists exactly once in its sequence.
alert_matches = alerts[
    alerts["matched_to_event"] == True
].copy()

print("Warnings marked matched:", len(alert_matches))

merged = matched.merge(
    alert_matches,
    left_on=["sequence_id", "matched_warning_id"],
    right_on=["sequence_id", "warning_id"],
    how="left",
    suffixes=("_event", "_alert"),
    indicator=True
)

missing_warning_links = (merged["_merge"] != "both").sum()
print("Matched events without corresponding alert:", missing_warning_links)

# Verify same cell and valid lead time.
wrong_cell = (
    (merged["grid_x_event"] != merged["grid_x_alert"])
    | (merged["grid_y_event"] != merged["grid_y_alert"])
).sum()

invalid_lead = (
    (merged["lead_time_frames"] < 1)
    | (merged["lead_time_frames"] > 30)
).sum()

print("Wrong-cell matches:", wrong_cell)
print("Invalid lead-time matches:", invalid_lead)

# Pooled metrics.
total_events = len(events)
total_detected = len(matched)
eligible = int(alerts["eligible_warning"].sum())
matched_alerts = int(alerts["matched_to_event"].sum())

print("\n" + "=" * 75)
print("POOLED METRICS")
print("=" * 75)

print("Proxy-defined events:", total_events)
print("Events with warnings:", total_detected)
print("Event detection rate:",
      round(total_detected / total_events, 4) if total_events else "N/A")

print("Eligible warnings:", eligible)
print("Matched warnings:", matched_alerts)
print("Unmatched warnings:", eligible - matched_alerts)
print("Warning precision:",
      round(matched_alerts / eligible, 4) if eligible else "N/A")

print("Mean lead time:",
      round(matched["lead_time_seconds"].mean(), 4) if total_detected else "N/A")

print("Median lead time:",
      round(matched["lead_time_seconds"].median(), 4) if total_detected else "N/A")

assert duplicate_assignments == 0
assert len(alert_matches) == len(matched)
assert missing_warning_links == 0
assert wrong_cell == 0
assert invalid_lead == 0
assert matched_alerts == total_detected

print("\nALL ONE-TO-ONE MATCHING CHECKS PASSED.")
