from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import pandas as pd

from src.detection_tracking.configs.settings import DEFAULT_CONFIG, load_pipeline_config
from src.detection_tracking import schema
from src.detection_tracking.detection import BackgroundModel, ConnectedComponentDropletDetector
from src.detection_tracking.detection.parallel import iter_detections_parallel, resolve_worker_count
from src.detection_tracking.io import save_detection_csvs
from src.detection_tracking.preview import make_preview_frame
from src.detection_tracking.tracking import DropletTracker


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=None)
    known, _ = config_parser.parse_known_args(argv)
    config = load_pipeline_config(known.config)
    parser = argparse.ArgumentParser(
        description="Run the behavior-preserving droplet detection + tracking pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML file with per-experiment overrides of the default pipeline parameters.",
    )
    parser.add_argument("--video-path", type=Path, default=None, help="Input video file.")
    parser.add_argument(
        "--raw-video-dir",
        type=Path,
        default=config.input.raw_video_dir,
        help="Directory searched when --video-path is not provided.",
    )
    parser.add_argument(
        "--video-file-name",
        default=config.input.video_file_name,
        help="Video filename to find inside --raw-video-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.output.processed_dir,
        help="Base output directory. The experiment folder is created inside this path.",
    )
    parser.add_argument(
        "--experiment-name",
        default=config.output.experiment_name,
        help="Experiment/output folder name. Defaults to the configured value.",
    )
    parser.add_argument(
        "--max-analyzed-frames",
        type=int,
        default=config.input.max_analyzed_frames,
        help="Optional frame limit. Defaults to the configured value.",
    )
    parser.add_argument(
        "--live-preview",
        action="store_true",
        default=None,
        help="Enable the existing OpenCV live preview.",
    )
    parser.add_argument(
        "--no-live-preview",
        action="store_false",
        dest="live_preview",
        help="Disable the existing OpenCV live preview.",
    )
    parser.add_argument(
        "--full-csv-export",
        action="store_true",
        default=None,
        help="Write all_frame_features.csv and tracked_features.csv.",
    )
    parser.add_argument(
        "--no-full-csv-export",
        action="store_false",
        dest="full_csv_export",
        help="Disable CSV export.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Processes used for detection. 0 (default) = automatic: 1 for runs under 1000 frames, "
        "otherwise all CPU cores but one (at most 8). The output does not depend on this value. "
        "The live preview always uses 1.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=5000,
        help="Append results to *.partial.csv every this many frames, so an interrupted run keeps "
        "what it had. The partial files are removed once the final CSVs are written. 0 disables.",
    )
    return parser.parse_args(argv)


PARTIAL_SUFFIX = ".partial.csv"


def _partial_paths(output_dir: Path) -> tuple[Path, Path]:
    return (
        output_dir / (Path(schema.ALL_FRAME_FEATURES_CSV).stem + PARTIAL_SUFFIX),
        output_dir / (Path(schema.TRACKED_FEATURES_CSV).stem + PARTIAL_SUFFIX),
    )


def _append_checkpoint(path: Path, frames: list[pd.DataFrame]) -> None:
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return
    pd.concat(frames, ignore_index=True).to_csv(path, mode="a", header=not path.exists(), index=False)


def find_video(raw_video_dir: Path, video_file_name: str | None = None) -> Path:
    supported_extensions = ["mp4", "avi", "mov", "mkv"]

    if video_file_name:
        candidate = raw_video_dir / video_file_name
        if candidate.exists():
            return candidate

        root = raw_video_dir / Path(video_file_name).stem
        for extension in supported_extensions:
            candidate_with_ext = root.with_suffix(f".{extension}")
            if candidate_with_ext.exists():
                return candidate_with_ext

        raise FileNotFoundError(
            f"Unable to find video '{video_file_name}' in {raw_video_dir}."
        )

    for extension in supported_extensions:
        for candidate in sorted(raw_video_dir.glob(f"*.{extension}")):
            return candidate

    raise FileNotFoundError(f"No supported video file found in {raw_video_dir}")


def resolve_video_path(args: argparse.Namespace) -> Path:
    if args.video_path is not None:
        if not args.video_path.exists():
            raise FileNotFoundError(f"Video path does not exist: {args.video_path}")
        return args.video_path

    if not args.raw_video_dir.exists():
        raise FileNotFoundError(f"Raw video directory does not exist: {args.raw_video_dir}")
    return find_video(args.raw_video_dir, args.video_file_name)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_pipeline_config(args.config)

    video_path = resolve_video_path(args)
    run_live_preview = config.preview.run_live_preview if args.live_preview is None else args.live_preview
    run_full_csv_export = config.output.run_full_csv_export if args.full_csv_export is None else args.full_csv_export
    max_analyzed_frames = args.max_analyzed_frames

    print(f"Using video: {video_path.name}")
    print("Background is being calculated...")

    experiment_name = args.experiment_name or video_path.stem
    output_dir = args.output_dir / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    background_gray = BackgroundModel(video_path, config.background).build()
    if run_live_preview:
        background_preview = cv2.cvtColor(background_gray, cv2.COLOR_GRAY2BGR)
        cv2.imshow("Background Model", background_preview)

    detector = ConnectedComponentDropletDetector(config.detection)
    tracker = DropletTracker(config.tracking)

    tracked_frames = []
    raw_frames = []

    features_partial, tracked_partial = _partial_paths(output_dir)
    checkpoint_every = args.checkpoint_every if run_full_csv_export else 0
    checkpointed_frames = 0
    if checkpoint_every:
        for stale in (features_partial, tracked_partial):
            stale.unlink(missing_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    analyzed_frames = max_analyzed_frames if max_analyzed_frames is not None else None
    paused = False
    step_frame = False
    frame_id = 0
    started = time.perf_counter()

    frames_to_process = total_frames if total_frames > 0 else None
    if max_analyzed_frames is not None:
        frames_to_process = (
            max_analyzed_frames if frames_to_process is None else min(frames_to_process, max_analyzed_frames)
        )
    workers = 1 if run_live_preview else resolve_worker_count(args.workers, frames_to_process)
    print(f"Detection processes: {workers}")

    def record(detections: pd.DataFrame, tracked: pd.DataFrame) -> bool:
        """Book-keeping after one frame. Returns False when the frame limit is reached."""
        nonlocal frame_id, checkpointed_frames
        if run_full_csv_export:
            raw_frames.append(detections)
            tracked_frames.append(tracked)

        frame_id += 1

        if checkpoint_every and frame_id % checkpoint_every == 0:
            _append_checkpoint(features_partial, raw_frames[checkpointed_frames:])
            _append_checkpoint(tracked_partial, tracked_frames[checkpointed_frames:])
            checkpointed_frames = frame_id

        if frame_id % 1000 == 0:
            rate = frame_id / max(time.perf_counter() - started, 1e-9)
            if analyzed_frames is not None:
                remaining = max(analyzed_frames - frame_id, 0)
                print(f"Processed {frame_id} frames; {remaining} frames remain (limit). [{rate:.0f} frames/s]")
            elif total_frames > 0:
                remaining = max(total_frames - frame_id, 0)
                print(f"Processed {frame_id} frames; {remaining} frames remain. [{rate:.0f} frames/s]")
            else:
                print(f"Processed {frame_id} frames. [{rate:.0f} frames/s]")

        if max_analyzed_frames is not None and frame_id >= max_analyzed_frames:
            print(f"Reached max analyzed frames: {max_analyzed_frames}")
            return False
        return True

    def read_frames():
        """Decode the video in order, stopping at the frame limit."""
        index = 0
        while True:
            success, frame = capture.read()
            if not success:
                return
            yield index, frame
            index += 1
            if max_analyzed_frames is not None and index >= max_analyzed_frames:
                return

    if run_live_preview:
        print("Controls: space=toggle pause/play, n=next frame when paused, q=quit")
    elif workers > 1:
        for _, detections in iter_detections_parallel(
            read_frames(), config.detection, background_gray, workers
        ):
            record(detections, tracker.update(detections))
    else:
        for index, frame in read_frames():
            detections = detector.detect_features(frame, index, background_gray)
            record(detections, tracker.update(detections))

    while run_live_preview:
        if not paused or step_frame:
            success, frame = capture.read()
            if not success:
                break

            result = detector.detect(frame, frame_id, background_gray)
            tracked = tracker.update(result.detections)

            if run_live_preview:
                preview = make_preview_frame(
                    cropped_frame=result.cropped_frame,
                    processed_image=result.filled_mask,
                    tracked_features=tracked,
                )
                cv2.imshow("Droplet Live Preview", preview)

            step_frame = False
            if not record(result.detections, tracked):
                break

        delay = config.preview.video_playback_delay_ms if not paused else 0
        key = cv2.waitKey(delay) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            paused = not paused
        if key == ord("n") and paused:
            step_frame = True

    capture.release()
    if run_live_preview:
        cv2.destroyAllWindows()

    if run_full_csv_export:
        save_detection_csvs(output_dir, raw_frames, tracked_frames)
        for partial in (features_partial, tracked_partial):
            partial.unlink(missing_ok=True)
        print(f"Saved all_frame_features.csv and tracked_features.csv to {output_dir}")
