from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.detection_tracking import schema
from src.detection_tracking.cli import main as run_pipeline
from src.detection_tracking.configs.settings import DEFAULT_CONFIG, load_pipeline_config, pipeline_config_from_dict
from src.detection_tracking.qc import build_report, compare_to_reference, summarize_tracks

RADIUS = 12
SPEED = 3
SPACING = 97  # not a multiple of SPEED * background sampling interval, or discs alias into the background
N_FRAMES = 200


def write_synthetic_video(path: Path) -> None:
    """Dark discs moving left to right along two lanes of a bright 200x320 frame."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 200))
    assert writer.isOpened()
    for frame_index in range(N_FRAMES):
        frame = np.full((200, 320, 3), 200, dtype=np.uint8)
        for lane_y, phase in ((50, 0), (110, 40)):
            for start in range(-10 * SPACING, 320, SPACING):
                x = start + phase + SPEED * frame_index
                if -RADIUS < x < 320 + RADIUS:
                    cv2.circle(frame, (int(x), lane_y), RADIUS, (40, 40, 40), -1)
        writer.write(frame)
    writer.release()


@pytest.fixture(scope="module")
def tracked_csv(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("detection_tracking")
    video = root / "synthetic.avi"
    write_synthetic_video(video)
    run_pipeline(
        ["--video-path", str(video), "--output-dir", str(root / "processed"), "--experiment-name", "synthetic",
         "--no-live-preview"]
    )
    return root / "processed" / "synthetic" / schema.TRACKED_FEATURES_CSV


def test_pipeline_tracks_synthetic_droplets(tracked_csv: Path) -> None:
    tracked = pd.read_csv(tracked_csv)
    assert tracked[schema.TRACK_ID].notna().all()
    assert set(schema.EFD_COLUMNS) <= set(tracked.columns)

    interior = tracked[(tracked[schema.CENTROID_X] > 3 * RADIUS) & (tracked[schema.CENTROID_X] < 320 - 3 * RADIUS)]
    assert np.median(interior[schema.AREA]) == pytest.approx(np.pi * RADIUS**2, rel=0.15)
    assert set(np.round(interior[schema.CENTROID_Y] / 10) * 10) == {50, 110}

    summary = summarize_tracks(tracked)
    assert summary["step_px_per_frame_median"] == pytest.approx(SPEED, abs=0.5)
    assert summary["interior_birth_fraction"] == 0.0
    assert summary["interior_death_fraction"] == 0.0
    assert summary["gap_frame_fraction"] == 0.0


def test_qc_report_against_itself_and_a_degraded_copy(tracked_csv: Path, tmp_path: Path) -> None:
    report = build_report(tracked_csv, reference_csv=tracked_csv)
    comparison = report["comparison"]
    assert comparison["new_detections_matched_fraction"] == 1.0
    assert comparison["reference_detections_matched_fraction"] == 1.0
    assert comparison["new_tracks_spanning_multiple_reference_tracks"] == 0

    tracked = pd.read_csv(tracked_csv)
    missing_frames = tracked[tracked[schema.FRAME] % 10 != 0]
    comparison = compare_to_reference(missing_frames, tracked)
    assert comparison["new_detections_matched_fraction"] == 1.0
    assert comparison["frames_only_in_reference"] > 0

    missing_track = tracked[tracked[schema.TRACK_ID] != tracked[schema.TRACK_ID].iloc[0]]
    comparison = compare_to_reference(missing_track, tracked)
    assert comparison["new_detections_matched_fraction"] == 1.0
    assert comparison["reference_detections_matched_fraction"] < 1.0

    shifted = tracked.assign(**{schema.CENTROID_X: tracked[schema.CENTROID_X] + 10.0})
    assert compare_to_reference(shifted, tracked)["new_detections_matched_fraction"] == 0.0


def test_config_overrides_and_typo_rejection(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text("detection_tracking:\n  detection:\n    min_object_area: 250\n", encoding="utf-8")
    config = load_pipeline_config(config_path)
    assert config.detection.min_object_area == 250
    assert config.tracking == DEFAULT_CONFIG.tracking

    with pytest.raises(KeyError):
        pipeline_config_from_dict({"detection": {"min_objekt_area": 1}})
    with pytest.raises(KeyError):
        pipeline_config_from_dict({"detektion": {}})


def test_shipped_config_matches_defaults() -> None:
    config = load_pipeline_config(Path("configs/detection/confined_droplets_2.yml"))
    assert config.background == DEFAULT_CONFIG.background
    assert config.detection == DEFAULT_CONFIG.detection
    assert config.tracking == DEFAULT_CONFIG.tracking
