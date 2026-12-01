"""Run droplet detection on several CPU cores.

Detection of one frame does not depend on any other frame, so frames can be detected in
parallel. Tracking does depend on frame order, so results are always handed back in the order
the frames were read; the caller feeds them to the tracker one by one exactly as before.

The video is decoded by the caller in a single sequential pass and frames are shipped to the
workers, so frame numbering never relies on seeking inside the video file.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from typing import Iterable, Iterator

import cv2
import numpy as np
import pandas as pd

from src.detection_tracking.configs.settings import DropletDetectionConfig

from .pipeline import ConnectedComponentDropletDetector

# Below this many frames a pool costs more to start than it saves (smoke runs, unit tests).
MIN_FRAMES_FOR_AUTO_PARALLEL = 1000
MAX_AUTO_WORKERS = 8

_worker_detector: ConnectedComponentDropletDetector | None = None
_worker_background: np.ndarray | None = None


def resolve_worker_count(requested: int | None, frames_to_process: int | None) -> int:
    """Turn the --workers option into a process count.

    A positive number is used as given. None or 0 means automatic: one process for short runs,
    otherwise all cores but one, capped at MAX_AUTO_WORKERS.
    """
    if requested is not None and requested < 0:
        raise ValueError("--workers cannot be negative")
    if requested:
        return requested
    if frames_to_process is not None and 0 < frames_to_process < MIN_FRAMES_FOR_AUTO_PARALLEL:
        return 1
    return max(1, min(MAX_AUTO_WORKERS, (os.cpu_count() or 2) - 1))


def _init_worker(config: DropletDetectionConfig, background_gray: np.ndarray) -> None:
    global _worker_detector, _worker_background
    cv2.setNumThreads(1)  # one core per worker; the pool provides the parallelism
    _worker_detector = ConnectedComponentDropletDetector(config)
    _worker_background = background_gray


def _detect_batch(batch: list[tuple[int, np.ndarray]]) -> list[tuple[int, pd.DataFrame]]:
    assert _worker_detector is not None and _worker_background is not None
    return [
        (frame_id, _worker_detector.detect_features(frame, frame_id, _worker_background))
        for frame_id, frame in batch
    ]


def iter_detections_parallel(
    frames: Iterable[tuple[int, np.ndarray]],
    config: DropletDetectionConfig,
    background_gray: np.ndarray,
    workers: int,
    batch_size: int = 8,
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Yield (frame_id, detections) for every frame, in the order the frames were given.

    At most `3 * workers` batches are in flight, so memory stays bounded however long the
    video is.
    """
    max_pending = 3 * workers
    # "spawn" on every OS (it is the only option on Windows): forking a process that has already
    # started OpenCV's thread pool can deadlock the workers.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(config, background_gray),
    ) as pool:
        pending: deque = deque()
        batch: list[tuple[int, np.ndarray]] = []
        for item in frames:
            batch.append(item)
            if len(batch) < batch_size:
                continue
            pending.append(pool.submit(_detect_batch, batch))
            batch = []
            while len(pending) >= max_pending:
                yield from pending.popleft().result()
        if batch:
            pending.append(pool.submit(_detect_batch, batch))
        while pending:
            yield from pending.popleft().result()
