"""Geometry-free quality checks for a tracked_features.csv, plus comparison against a reference run.

These numbers are what decides whether a detection/tracking run (and the parameters behind it)
is acceptable, so they are deliberately computed from the tracks alone: no channel mask,
centerline, or device config is needed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.detection_tracking import schema
from src.detection_tracking.tracking import centroid_columns

SHORT_TRACK_FRAMES = 5
MERGED_AREA_RATIO = 1.5
FRAGMENT_AREA_RATIO = 0.5
INTERIOR_EVENT_DIAMETERS = 3.0


def summarize_tracks(tracked: pd.DataFrame) -> dict:
    """Return summary statistics for one tracked_features table."""
    if tracked.empty:
        return {"n_detections": 0, "n_tracks": 0, "n_frames_with_detections": 0}

    x_col, y_col = centroid_columns(tracked)
    tracked = tracked.sort_values([schema.TRACK_ID, schema.FRAME])
    first_frame = int(tracked[schema.FRAME].min())
    last_frame = int(tracked[schema.FRAME].max())

    per_frame = tracked.groupby(schema.FRAME).size()
    area = tracked[schema.AREA].to_numpy(dtype=float)
    median_area = float(np.median(area))
    median_diameter = 2.0 * float(np.sqrt(median_area / np.pi))

    groups = tracked.groupby(schema.TRACK_ID, sort=False)
    length = groups.size()
    span = groups[schema.FRAME].max() - groups[schema.FRAME].min() + 1
    start = groups.first()
    end = groups.last()

    # A droplet should be born at the inlet and die at the outlet. Without geometry, "the inlet" is
    # where tracks typically start and "the outlet" where they typically end; a track that starts or
    # ends far from those points (and not because the video itself started or ended) was fragmented.
    edge_frames = 2
    born_late = start[schema.FRAME] > first_frame + edge_frames
    died_early = end[schema.FRAME] < last_frame - edge_frames
    tolerance = INTERIOR_EVENT_DIAMETERS * median_diameter
    inlet = np.array([start.loc[born_late, x_col].median(), start.loc[born_late, y_col].median()])
    outlet = np.array([end.loc[died_early, x_col].median(), end.loc[died_early, y_col].median()])
    birth_distance = np.hypot(start[x_col] - inlet[0], start[y_col] - inlet[1])
    death_distance = np.hypot(end[x_col] - outlet[0], end[y_col] - outlet[1])
    interior_birth = born_late & (birth_distance > tolerance)
    interior_death = died_early & (death_distance > tolerance)

    dx = groups[x_col].diff()
    dy = groups[y_col].diff()
    dframe = groups[schema.FRAME].diff()
    step = (np.hypot(dx, dy) / dframe).dropna().to_numpy(dtype=float)

    return {
        "n_detections": int(len(tracked)),
        "n_frames_with_detections": int(per_frame.size),
        "frame_range": [first_frame, last_frame],
        "detections_per_frame_mean": float(per_frame.mean()),
        "detections_per_frame_std": float(per_frame.std(ddof=0)),
        "median_area_px2": median_area,
        "median_equivalent_diameter_px": median_diameter,
        "area_cv": float(np.std(area) / np.mean(area)),
        "merged_detection_fraction": float(np.mean(area > MERGED_AREA_RATIO * median_area)),
        "fragment_detection_fraction": float(np.mean(area < FRAGMENT_AREA_RATIO * median_area)),
        "n_tracks": int(length.size),
        "track_length_median_frames": float(length.median()),
        "short_track_fraction": float(np.mean(length < SHORT_TRACK_FRAMES)),
        "gap_frame_fraction": float(1.0 - length.sum() / span.sum()),
        "interior_birth_fraction": float(interior_birth.mean()),
        "interior_death_fraction": float(interior_death.mean()),
        "step_px_per_frame_median": float(np.median(step)) if step.size else float("nan"),
        "step_px_per_frame_p99": float(np.percentile(step, 99)) if step.size else float("nan"),
        "step_px_per_frame_max": float(step.max()) if step.size else float("nan"),
    }


def compare_to_reference(tracked: pd.DataFrame, reference: pd.DataFrame, match_radius_px: float = 3.0) -> dict:
    """Match detections frame by frame (nearest centroid within match_radius_px) against a reference run."""
    x_col, y_col = centroid_columns(tracked)
    ref_x, ref_y = centroid_columns(reference)
    frames = sorted(set(tracked[schema.FRAME]) & set(reference[schema.FRAME]))
    new_by_frame = dict(tuple(tracked.groupby(schema.FRAME)))
    ref_by_frame = dict(tuple(reference.groupby(schema.FRAME)))

    matched = 0
    offsets: list[np.ndarray] = []
    n_new = 0
    n_ref = 0
    pairs: list[pd.DataFrame] = []
    for frame in frames:
        new_frame = new_by_frame[frame]
        ref_frame = ref_by_frame[frame]
        n_new += len(new_frame)
        n_ref += len(ref_frame)
        distance, index = cKDTree(ref_frame[[ref_x, ref_y]].to_numpy(dtype=float)).query(
            new_frame[[x_col, y_col]].to_numpy(dtype=float)
        )
        ok = distance <= match_radius_px
        # A reference detection may be claimed by one new detection only.
        claimed = pd.Series(np.where(ok, index, -1))
        ok &= ~(claimed.duplicated().to_numpy() & (claimed.to_numpy() >= 0))
        matched += int(ok.sum())
        offsets.append(distance[ok])
        if schema.TRACK_ID in new_frame and schema.TRACK_ID in ref_frame:
            pairs.append(
                pd.DataFrame(
                    {
                        "new": new_frame[schema.TRACK_ID].to_numpy()[ok],
                        "ref": ref_frame[schema.TRACK_ID].to_numpy()[index[ok]],
                    }
                )
            )

    all_offsets = np.concatenate(offsets) if offsets else np.array([])
    result = {
        "common_frames": len(frames),
        "frames_only_in_new": int(len(set(tracked[schema.FRAME]) - set(reference[schema.FRAME]))),
        "frames_only_in_reference": int(len(set(reference[schema.FRAME]) - set(tracked[schema.FRAME]))),
        "match_radius_px": float(match_radius_px),
        "new_detections_matched_fraction": matched / n_new if n_new else float("nan"),
        "reference_detections_matched_fraction": matched / n_ref if n_ref else float("nan"),
        "matched_centroid_offset_mean_px": float(all_offsets.mean()) if all_offsets.size else float("nan"),
        "matched_centroid_offset_max_px": float(all_offsets.max()) if all_offsets.size else float("nan"),
    }
    if pairs:
        pair_table = pd.concat(pairs, ignore_index=True).dropna()
        # Track identity agrees when each new track maps onto exactly one reference track and back.
        result["new_tracks_spanning_multiple_reference_tracks"] = int(
            (pair_table.groupby("new")["ref"].nunique() > 1).sum()
        )
        result["reference_tracks_spanning_multiple_new_tracks"] = int(
            (pair_table.groupby("ref")["new"].nunique() > 1).sum()
        )
    return result


def build_report(tracked_csv: Path, reference_csv: Path | None = None, match_radius_px: float = 3.0) -> dict:
    tracked = pd.read_csv(tracked_csv)
    report = {"tracked_csv": str(tracked_csv), "summary": summarize_tracks(tracked)}
    if reference_csv is not None:
        reference = pd.read_csv(reference_csv)
        report["reference_csv"] = str(reference_csv)
        report["reference_summary"] = summarize_tracks(reference)
        report["comparison"] = compare_to_reference(tracked, reference, match_radius_px)
    return report
