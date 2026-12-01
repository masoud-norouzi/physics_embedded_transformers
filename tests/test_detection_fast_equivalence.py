"""The fast detector must return exactly what the original detector returned.

`_reference_pipeline.py` is a frozen copy of the detector from before the bounding-box crops and
parallel detection were added. These tests compare the two on frames that exercise every branch:
ring-shaped droplets (hole markers), solid droplets (fallback split), touching droplets, merged
blobs, droplets clipped by the frame edge, noise specks, and an empty frame.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.detection_tracking import schema
from src.detection_tracking.cli import main as run_pipeline
from src.detection_tracking.configs.settings import DropletDetectionConfig
from src.detection_tracking.detection._reference_pipeline import (
    ConnectedComponentDropletDetector as ReferenceDetector,
)
from src.detection_tracking.detection.pipeline import ConnectedComponentDropletDetector

HEIGHT, WIDTH, CROP = 300, 280, 35
BRIGHT, DARK = 180, 50


def _synthetic_frames(n_frames: int = 36) -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    frames = []
    for index in range(n_frames):
        gray = np.full((HEIGHT, WIDTH), BRIGHT, dtype=np.uint8)
        n_droplets = int(rng.integers(4, 26))
        for _ in range(n_droplets):
            # Centres may fall outside the frame, so some droplets are clipped by every edge.
            centre = (int(rng.integers(-6, WIDTH + 6)), int(rng.integers(-6, HEIGHT - CROP + 6)))
            axes = (int(rng.integers(5, 16)), int(rng.integers(5, 16)))
            thickness = 3 if rng.random() < 0.6 else -1  # ring (bright centre) or solid
            cv2.ellipse(gray, centre, axes, float(rng.uniform(0, 180)), 0, 360, DARK, thickness)
        if index % 4 == 0:  # touching pair and a chain of three
            cv2.circle(gray, (100, 100), 11, DARK, 3)
            cv2.circle(gray, (119, 104), 11, DARK, 3)
            for k in range(3):
                cv2.circle(gray, (160 + 17 * k, 200), 10, DARK, -1)
        if index % 5 == 0:  # specks below and above min_object_area, plus non-droplet shapes
            for _ in range(10):
                cv2.circle(gray, (int(rng.integers(WIDTH)), int(rng.integers(HEIGHT))), int(rng.integers(1, 8)), 90, -1)
            cv2.rectangle(gray, (20, 30), (70, 48), DARK, -1)
            cv2.line(gray, (150, 20), (260, 40), DARK, 6)
        if index % 6 == 0:
            gray = cv2.GaussianBlur(gray, (0, 0), 1.5)
        frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    frames.append(np.full((HEIGHT, WIDTH, 3), BRIGHT, dtype=np.uint8))  # no droplets at all
    return frames


CONFIGS = {
    "defaults": DropletDetectionConfig(),
    "no_hole_markers": DropletDetectionConfig(use_prefill_hole_markers=False),
    "no_watershed": DropletDetectionConfig(use_watershed_split=False),
    "no_hole_fill": DropletDetectionConfig(fill_holes=False),
    "aggressive_split": DropletDetectionConfig(
        merged_area_ratio=1.1, max_split_objects=6, fallback_watershed_min_distance=3
    ),
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_fast_detector_matches_reference_exactly(name: str) -> None:
    config = CONFIGS[name]
    fast, reference = ConnectedComponentDropletDetector(config), ReferenceDetector(config)
    background = np.full((HEIGHT - CROP, WIDTH), BRIGHT, dtype=np.uint8)

    total = 0
    for frame_id, frame in enumerate(_synthetic_frames()):
        got = fast.detect(frame, frame_id, background)
        want = reference.detect(frame, frame_id, background)
        assert np.array_equal(got.binary_mask, want.binary_mask)
        assert np.array_equal(got.filled_mask, want.filled_mask)
        assert np.array_equal(got.labels, want.labels), f"label image differs in frame {frame_id}"
        assert np.array_equal(got.debug_frame, want.debug_frame)
        pd.testing.assert_frame_equal(got.detections, want.detections, check_exact=True)
        pd.testing.assert_frame_equal(
            fast.detect_features(frame, frame_id, background), want.detections, check_exact=True
        )
        total += len(want.detections)
    assert total > 100  # the comparison must not pass vacuously


def _write_video(path: Path, n_frames: int = 120) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 200))
    assert writer.isOpened()
    for index in range(n_frames):
        frame = np.full((200, 320, 3), 200, dtype=np.uint8)
        for lane_y, phase in ((50, 0), (110, 40)):
            for start in range(-970, 320, 97):
                x = start + phase + 3 * index
                if -12 < x < 332:
                    cv2.circle(frame, (int(x), lane_y), 12, (40, 40, 40), -1)
        writer.write(frame)
    writer.release()


def test_parallel_run_writes_the_same_csvs_as_a_single_process(tmp_path: Path) -> None:
    video = tmp_path / "synthetic.avi"
    _write_video(video)
    common = ["--video-path", str(video), "--output-dir", str(tmp_path), "--no-live-preview", "--checkpoint-every", "50"]
    run_pipeline(common + ["--experiment-name", "serial", "--workers", "1"])
    run_pipeline(common + ["--experiment-name", "parallel", "--workers", "2"])

    for name in (schema.ALL_FRAME_FEATURES_CSV, schema.TRACKED_FEATURES_CSV):
        assert (tmp_path / "serial" / name).read_bytes() == (tmp_path / "parallel" / name).read_bytes()
    assert not list(tmp_path.glob("*/*.partial.csv"))  # checkpoints are removed after a clean finish


def test_checkpoint_keeps_results_of_an_interrupted_run(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "synthetic.avi"
    _write_video(video)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("src.detection_tracking.cli.save_detection_csvs", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_pipeline(
            ["--video-path", str(video), "--output-dir", str(tmp_path), "--experiment-name", "run",
             "--no-live-preview", "--workers", "1", "--checkpoint-every", "50"]
        )
    partial = pd.read_csv(tmp_path / "run" / "tracked_features.partial.csv")
    assert partial[schema.FRAME].max() == 99  # frames 0-99 were saved before the interruption
    assert partial[schema.TRACK_ID].notna().all()
