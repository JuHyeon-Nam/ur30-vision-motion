"""Summarise peak tracking errors within a named phase of an RTDE CSV."""

import argparse
import csv
import json
import math
from pathlib import Path


def phase_peaks(rows, label):
    """Return per-joint absolute maxima in degrees. Input angles are in radians."""
    peaks = [0.0] * 6
    samples = 0
    for row in rows:
        if row["label"] != label:
            continue
        samples += 1
        for index in range(6):
            error = math.degrees(float(row[f"tq{index}"]) - float(row[f"q{index}"]))
            if not math.isfinite(error):
                raise ValueError(f"Non-finite J{index + 1} error at sample {samples}")
            peaks[index] = max(peaks[index], abs(error))
    if not samples:
        raise ValueError("No matching phase in this recording")
    return {"samples": samples, "peak_deg": {f"J{i + 1}": x for i, x in enumerate(peaks)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--label", required=True, help="Exact phase name")
    args = parser.parse_args()
    with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
        summary = phase_peaks(csv.DictReader(stream), args.label)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
