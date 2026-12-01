"""Write a JSON quality report for a tracked_features.csv, optionally compared against a reference run.

Example:
    python scripts/detection/qc_tracks.py outputs/processed/2/tracked_features.csv \
        --reference data/processed/2/tracked_features.csv
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.detection_tracking.qc import build_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tracked_csv", type=Path)
    parser.add_argument("--reference", type=Path, default=None, help="Reference tracked_features.csv to compare against.")
    parser.add_argument("--match-radius-px", type=float, default=3.0)
    parser.add_argument("--output", type=Path, default=None, help="Defaults to qc_report.json next to tracked_csv.")
    args = parser.parse_args(argv)

    report = build_report(args.tracked_csv, args.reference, args.match_radius_px)
    output = args.output or args.tracked_csv.with_name("qc_report.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
