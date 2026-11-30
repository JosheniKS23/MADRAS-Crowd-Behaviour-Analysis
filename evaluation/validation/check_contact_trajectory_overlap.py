
from pathlib import Path
import re
import pandas as pd

BASE = Path(r"D:\CV\Data_Madras")
TOPVIEW_DIR = BASE / "TopView_trajectories"
CONTACT_FILE = (
    BASE / "GPS_traces_&_physical_contacts" / "contacts.csv"
)

COLUMNS = [
    "id", "frame", "x_m", "y_m", "z_m",
    "id_global", "t_s", "x_RGF", "y_RGF"
]


def parse_clock(value):
    if pd.isna(value):
        return None

    parts = str(value).strip().split(":")
    if len(parts) != 3:
        return None

    try:
        return (
            int(parts[0]) * 3600
            + int(parts[1]) * 60
            + float(parts[2])
        )
    except ValueError:
        return None


# ---------------------------------------------------------
# 1. TOPVIEW SESSION DURATIONS
# ---------------------------------------------------------

print("=" * 75)
print("TOPVIEW SESSION DURATIONS")
print("=" * 75)

topview_records = []
invalid_files = []

for path in sorted(TOPVIEW_DIR.glob("*.txt")):

    content = path.read_text(
        encoding="utf-8-sig",
        errors="ignore"
    )

    match = re.search(
        r"recording started at\s+(\S+)",
        content
    )

    if not match:
        print("START TIME NOT FOUND:", path.name)
        invalid_files.append(path.name)
        continue

    start_text = match.group(1)

    try:
        start_time = pd.Timestamp(start_text)

        # Contact CSV uses local wall-clock time.
        # Remove timezone after parsing the +01:00
        # TopView timestamp, retaining the same local time.
        if start_time.tzinfo is not None:
            start_time = start_time.tz_localize(None)

    except Exception:
        print(
            "INVALID START TIMESTAMP:",
            path.name,
            start_text
        )
        invalid_files.append(path.name)
        continue

    frame_min = None
    frame_max = None
    row_count = 0

    try:
        for chunk in pd.read_csv(
            path,
            sep=r"\s+",
            comment="#",
            header=None,
            names=COLUMNS,
            usecols=["frame"],
            chunksize=200000
        ):

            frames = pd.to_numeric(
                chunk["frame"],
                errors="coerce"
            ).dropna()

            if len(frames):
                current_min = int(frames.min())
                current_max = int(frames.max())

                frame_min = (
                    current_min if frame_min is None
                    else min(frame_min, current_min)
                )

                frame_max = (
                    current_max if frame_max is None
                    else max(frame_max, current_max)
                )

                row_count += len(frames)

        if frame_max is None:
            raise ValueError("No valid frame values found.")

        duration = (frame_max - frame_min) / 30.0

        end_time = (
            start_time
            + pd.to_timedelta(duration, unit="s")
        )

        topview_records.append({
            "sequence": path.stem,
            "start": start_time,
            "end": end_time,
            "duration_seconds": duration,
            "frame_min": frame_min,
            "frame_max": frame_max,
            "rows": row_count
        })

        print(
            f"{path.stem}: {start_time} -> {end_time} | "
            f"{duration:.2f}s | {row_count:,} observations"
        )

    except Exception as e:
        print("ERROR:", path.name, repr(e))
        invalid_files.append(path.name)


topview = pd.DataFrame(topview_records)


# ---------------------------------------------------------
# 2. CONTACT SESSION TIMES
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("CONTACT SESSION TIME RANGES")
print("=" * 75)

contacts = pd.read_csv(CONTACT_FILE)

contact_records = []

for _, row in contacts.iterrows():

    duration = parse_clock(row["Duration"])
    stop_clock = parse_clock(row["Time-of-stop"])

    if duration is None or stop_clock is None:
        continue

    date = pd.to_datetime(
        row["Date"],
        format="%d/%m/%Y",
        errors="coerce"
    )

    if pd.isna(date):
        continue

    stop_datetime = (
        date + pd.to_timedelta(stop_clock, unit="s")
    )

    start_datetime = (
        stop_datetime - pd.to_timedelta(duration, unit="s")
    )

    contact_records.append({
        "subject": row["Name"],
        "start": start_datetime,
        "end": stop_datetime,
        "duration_seconds": duration,
        "reported_collisions": row[
            "Total-number-of-collisions"
        ]
    })

contact_sessions = pd.DataFrame(contact_records)

for _, row in contact_sessions.iterrows():
    print(
        f"{row['subject']}: "
        f"{row['start']} -> {row['end']} | "
        f"collisions={row['reported_collisions']}"
    )


# ---------------------------------------------------------
# 3. FIND OVERLAPS
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("TOPVIEW / CONTACT SESSION OVERLAPS")
print("=" * 75)

overlaps = []

for _, t in topview.iterrows():

    for _, c in contact_sessions.iterrows():

        overlap_start = max(t["start"], c["start"])
        overlap_end = min(t["end"], c["end"])

        overlap_seconds = (
            overlap_end - overlap_start
        ).total_seconds()

        if overlap_seconds > 0:

            overlaps.append({
                "sequence": t["sequence"],
                "subject": c["subject"],
                "sequence_start": t["start"],
                "sequence_end": t["end"],
                "contact_start": c["start"],
                "contact_end": c["end"],
                "overlap_start": overlap_start,
                "overlap_end": overlap_end,
                "overlap_seconds": overlap_seconds,
                "reported_collisions": c[
                    "reported_collisions"
                ]
            })


if overlaps:

    overlap_df = pd.DataFrame(overlaps)

    print(
        overlap_df.to_string(
            index=False,
            formatters={
                "overlap_seconds": "{:.2f}".format
            }
        )
    )

else:
    overlap_df = pd.DataFrame()
    print("No temporal overlaps found.")


# ---------------------------------------------------------
# 4. SAVE RESULTS
# ---------------------------------------------------------

OUTPUT_DIR = (
    BASE.parent
    / "results"
    / "transition_prediction"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

topview.to_csv(
    OUTPUT_DIR / "topview_session_durations.csv",
    index=False
)

contact_sessions.to_csv(
    OUTPUT_DIR / "contact_session_durations.csv",
    index=False
)

overlap_df.to_csv(
    OUTPUT_DIR / "contact_trajectory_overlaps.csv",
    index=False
)

print("\n" + "=" * 75)
print("SUMMARY")
print("=" * 75)

print("Valid TopView sequences:", len(topview))
print("Contact sessions:", len(contact_sessions))
print("Temporal overlaps:", len(overlaps))
print("Files requiring timestamp investigation:", invalid_files)

print("\nResults saved to:", OUTPUT_DIR)
