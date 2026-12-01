"""Run droplet detection + tracking on one raw video.

Example:
    python scripts/detection/run_detection_tracking.py \
        --config configs/detection/confined_droplets_2.yml --no-live-preview
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.detection_tracking.cli import main


if __name__ == "__main__":
    main()
