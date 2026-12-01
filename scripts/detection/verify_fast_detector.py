"""Check on a REAL video that the fast detector returns exactly what the original one did.

Runs both detectors on the first N frames and compares every detection value and the label image.

Example:
    python scripts/detection/verify_fast_detector.py \
        --config configs/detection/confined_droplets_2.yml --frames 300
    python scripts/detection/verify_fast_detector.py \
        --config configs/detection/confined_droplets_2.yml --video-path "D:/.../4.avi" --frames 300
"""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd

from src.detection_tracking.cli import find_video
from src.detection_tracking.configs.settings import load_pipeline_config
from src.detection_tracking.detection import BackgroundModel, ConnectedComponentDropletDetector
from src.detection_tracking.detection._reference_pipeline import (
    ConnectedComponentDropletDetector as ReferenceDetector,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--video-path", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--start-frame", type=int, default=0, help="Skip this many frames first (read sequentially).")
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    video = args.video_path or find_video(config.input.raw_video_dir, config.input.video_file_name)
    print(f"Video: {video}")
    background = BackgroundModel(video, config.background).build()
    fast, reference = ConnectedComponentDropletDetector(config.detection), ReferenceDetector(config.detection)

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video}")
    for _ in range(args.start_frame):
        if not capture.read()[0]:
            break

    compared = detections = 0
    fast_seconds = reference_seconds = 0.0
    mismatches: list[str] = []
    for frame_id in range(args.start_frame, args.start_frame + args.frames):
        success, frame = capture.read()
        if not success:
            break
        t0 = time.perf_counter()
        got = fast.detect(frame, frame_id, background)
        t1 = time.perf_counter()
        want = reference.detect(frame, frame_id, background)
        t2 = time.perf_counter()
        fast_seconds += t1 - t0
        reference_seconds += t2 - t1
        compared += 1
        detections += len(want.detections)
        if not np.array_equal(got.labels, want.labels):
            mismatches.append(f"frame {frame_id}: label image differs")
            continue
        try:
            pd.testing.assert_frame_equal(got.detections, want.detections, check_exact=True)
        except AssertionError as error:
            mismatches.append(f"frame {frame_id}: {str(error).splitlines()[0]}")
    capture.release()

    if compared == 0:
        print("No frames were read.")
        return 2
    print(f"Compared {compared} frames, {detections} detections.")
    print(
        f"Original: {1e3 * reference_seconds / compared:.1f} ms/frame. "
        f"Fast: {1e3 * fast_seconds / compared:.1f} ms/frame "
        f"({reference_seconds / max(fast_seconds, 1e-9):.1f}x, single process)."
    )
    if mismatches:
        print(f"MISMATCH in {len(mismatches)} frames. First ones:")
        for line in mismatches[:10]:
            print("  " + line)
        return 1
    print("IDENTICAL: every detection value and every label image matches.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
