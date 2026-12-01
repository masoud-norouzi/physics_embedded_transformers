from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np
import pandas as pd
import pyefd
from scipy.ndimage import binary_fill_holes
from skimage import feature, measure, segmentation

from src.detection_tracking import schema
from src.detection_tracking.configs.settings import BackgroundConfig, DropletDetectionConfig

EFD_ORDER = 3
_EFD_SMOOTHING_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
# Margin (px) kept around a droplet's bounding box when its mask is smoothed on a crop.
# The 7x7 open+close reaches 3 px beyond the box, and a pixel's result depends on neighbours
# up to 3 px further out, so any margin >= 7 gives the same result as smoothing the full frame.
_EFD_CROP_MARGIN_PX = 8


@dataclass(frozen=True)
class DetectionResult:
    detections: pd.DataFrame
    binary_mask: np.ndarray
    filled_mask: np.ndarray
    labels: np.ndarray
    debug_frame: np.ndarray
    cropped_frame: np.ndarray


class BackgroundModel:
    def __init__(self, video_path: Path, config: BackgroundConfig):
        self.video_path = video_path
        self.config = config

    def build(self) -> np.ndarray:
        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video: {self.video_path}")

        frames: list[np.ndarray] = []
        frame_index = 0

        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_index % self.config.sample_every_n_frames != 0:
                frame_index += 1
                continue

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self.config.crop_bottom_px > 0 and self.config.crop_bottom_px < gray_frame.shape[0]:
                gray_frame = gray_frame[: -self.config.crop_bottom_px, :]

            frames.append(gray_frame)
            if self.config.max_background_frames is not None and len(frames) >= self.config.max_background_frames:
                break

            frame_index += 1

        capture.release()

        if not frames:
            raise RuntimeError("No background frames were captured for background model building.")

        stack = np.stack(frames, axis=0)
        if self.config.method == "percentile":
            background = np.percentile(stack, self.config.percentile, axis=0)
        elif self.config.method == "median":
            background = np.median(stack, axis=0)
        else:
            raise ValueError(f"Unsupported background method: {self.config.method}")

        return background.astype(np.uint8)


class ConnectedComponentDropletDetector:
    def __init__(self, config: DropletDetectionConfig):
        self.config = config

    def detect(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        background_gray: np.ndarray,
    ) -> DetectionResult:
        cropped_frame, binary, cleaned_bool, label_image, detections = self._detect_core(
            frame_bgr, frame_id, background_gray
        )
        debug_frame = self._render_debug_frame(cropped_frame, detections)

        return DetectionResult(
            detections=detections,
            binary_mask=binary,
            filled_mask=(cleaned_bool.astype(np.uint8) * 255),
            labels=label_image.astype(np.int32),
            debug_frame=debug_frame,
            cropped_frame=cropped_frame,
        )

    def detect_features(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        background_gray: np.ndarray,
    ) -> pd.DataFrame:
        """Same detections table as detect(), without building the preview/debug images."""
        return self._detect_core(frame_bgr, frame_id, background_gray)[4]

    def _detect_core(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        background_gray: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        cropped_frame = self._crop_frame(frame_bgr)
        gray_frame = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2GRAY)

        if background_gray is None:
            raise ValueError("Background image is required for background-based detection.")

        diff = cv2.absdiff(gray_frame, background_gray)
        diff = cv2.GaussianBlur(diff, (5, 5), 0)
        _, binary = cv2.threshold(
            diff,
            self.config.background_threshold,
            255,
            cv2.THRESH_BINARY,
        )

        binary_bool = binary > 0
        filled_bool = binary_bool
        if self.config.fill_holes:
            filled_bool = self._fill_holes_with_temporary_border(binary_bool)

        cleaned_bool = self._remove_small_objects(filled_bool, self.config.min_object_area)
        prefill_hole_markers = None
        if self.config.use_prefill_hole_markers and self.config.fill_holes:
            prefill_hole_markers = self._build_prefill_hole_markers(
                binary_bool=binary_bool,
                filled_bool=filled_bool,
                cleaned_bool=cleaned_bool,
            )

        if self.config.use_watershed_split:
            label_image = self._segment_with_watershed(cleaned_bool, prefill_hole_markers)
        else:
            label_image = measure.label(cleaned_bool)

        detections = self._extract_features(label_image, frame_id)
        return cropped_frame, binary, cleaned_bool, label_image, detections

    def _crop_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.config.crop_bottom_px > 0 and self.config.crop_bottom_px < frame_bgr.shape[0]:
            return frame_bgr[: -self.config.crop_bottom_px, :]
        return frame_bgr

    def _remove_small_objects(self, mask_bool: np.ndarray, min_area: int) -> np.ndarray:
        labeled = measure.label(mask_bool)
        if labeled.max() == 0:
            return np.zeros_like(mask_bool, dtype=bool)

        keep = np.bincount(labeled.ravel()) >= min_area
        keep[0] = False
        return keep[labeled]

    def _fill_holes_with_temporary_border(self, mask_bool: np.ndarray) -> np.ndarray:
        if mask_bool.size == 0:
            return mask_bool

        top_row = mask_bool[0].copy()
        bottom_row = mask_bool[-1].copy()

        augmented_mask = mask_bool.copy()
        augmented_mask[0, :] = True
        augmented_mask[-1, :] = True

        if mask_bool.ndim == 2 and min(mask_bool.shape) >= 3:
            # Same result as scipy's binary_fill_holes (background is 4-connected and counts as
            # "outside" when it reaches the frame edge), computed with one connected-components pass.
            _, background_labels = cv2.connectedComponents(
                (~augmented_mask).astype(np.uint8), connectivity=4
            )
            reaches_edge = np.zeros(int(background_labels.max()) + 1, dtype=bool)
            for edge in (
                background_labels[0, :],
                background_labels[-1, :],
                background_labels[:, 0],
                background_labels[:, -1],
            ):
                reaches_edge[edge] = True
            reaches_edge[0] = False
            filled = ~reaches_edge[background_labels]
        else:
            filled = binary_fill_holes(augmented_mask)

        filled[0, :] = top_row
        filled[-1, :] = bottom_row
        return filled

    def _build_prefill_hole_markers(
        self,
        binary_bool: np.ndarray,
        filled_bool: np.ndarray,
        cleaned_bool: np.ndarray,
    ) -> np.ndarray:
        hole_bool = filled_bool & ~binary_bool
        hole_labels = measure.label(hole_bool)
        markers = np.zeros_like(hole_labels, dtype=np.int32)

        marker_id = 1
        for region in measure.regionprops(hole_labels):
            if region.area < self.config.prefill_hole_marker_min_area:
                continue
            if region.area > self.config.prefill_hole_marker_max_area:
                continue

            coords = region.coords
            if cleaned_bool[coords[:, 0], coords[:, 1]].mean() < 0.95:
                continue

            markers[coords[:, 0], coords[:, 1]] = marker_id
            marker_id += 1

        return markers

    def _segment_with_watershed(
        self,
        mask_bool: np.ndarray,
        prefill_hole_markers: np.ndarray | None = None,
    ) -> np.ndarray:
        if not np.any(mask_bool):
            return measure.label(mask_bool)

        dist = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)
        if prefill_hole_markers is not None and prefill_hole_markers.max() > 0:
            label_image = self._segment_with_prefill_hole_markers(
                dist=dist,
                mask_bool=mask_bool,
                prefill_hole_markers=prefill_hole_markers,
            )
            return self._apply_watershed_fallback_per_object(label_image, dist)

        marker_mask = mask_bool.astype(np.uint8)
        coordinates = feature.peak_local_max(
            dist,
            min_distance=self.config.watershed_min_distance,
            labels=marker_mask,
        )

        markers = np.zeros(dist.shape, dtype=np.int32)
        for marker_id, (row, col) in enumerate(coordinates, start=1):
            markers[row, col] = marker_id

        if markers.max() == 0:
            label_image = self._segment_with_watershed_fallback(dist, mask_bool)
        else:
            label_image = segmentation.watershed(-dist, markers, mask=mask_bool)
            if label_image.max() <= 1:
                label_image = self._segment_with_watershed_fallback(dist, mask_bool)

        return self._apply_watershed_fallback_per_object(label_image, dist)

    def _segment_with_prefill_hole_markers(
        self,
        dist: np.ndarray,
        mask_bool: np.ndarray,
        prefill_hole_markers: np.ndarray,
    ) -> np.ndarray:
        connected_components = measure.label(mask_bool)
        output_labels = np.zeros_like(connected_components, dtype=np.int32)
        next_label = 1

        # Each component is processed on its bounding box only; the result is the same as
        # running on the full frame because nothing outside the component's mask is touched.
        for component in measure.regionprops(connected_components):
            box = component.slice
            component_mask = connected_components[box] == component.label
            component_markers = np.where(component_mask, prefill_hole_markers[box], 0).astype(np.int32)

            if component_markers.max() > 0:
                local_labels = segmentation.watershed(
                    -dist[box],
                    component_markers,
                    mask=component_mask,
                )
            else:
                local_labels = self._segment_with_watershed_fallback(dist, component_mask, box)

            output_box = output_labels[box]
            for local_label in np.unique(local_labels):
                if local_label == 0:
                    continue
                output_box[local_labels == local_label] = next_label
                next_label += 1

        return output_labels

    def _segment_with_watershed_fallback(
        self,
        dist: np.ndarray,
        mask_bool: np.ndarray,
        box: tuple[slice, slice] | None = None,
    ) -> np.ndarray:
        """Split one object. `mask_bool` covers `box` of the frame (the whole frame if box is None)."""
        if box is None:
            box = (slice(0, dist.shape[0]), slice(0, dist.shape[1]))
        fallback_distance = max(1, self.config.fallback_watershed_min_distance)
        label_image = self._watershed_local_split(dist, mask_bool, fallback_distance, box)
        if label_image.max() <= 1:
            return measure.label(mask_bool)
        return label_image

    def _apply_watershed_fallback_per_object(self, label_image: np.ndarray, dist: np.ndarray) -> np.ndarray:
        regions = list(measure.regionprops(label_image))
        if not regions:
            return label_image

        areas = [region.area for region in regions]
        median_area = float(np.median(areas))
        if median_area <= 0:
            return label_image

        next_label = int(label_image.max())
        output_labels = label_image.copy()

        for region in regions:
            if region.area <= self.config.merged_area_ratio * median_area:
                continue

            box = region.slice
            object_mask = label_image[box] == region.label
            if not np.any(object_mask):
                continue

            local_labels = self._watershed_local_split(
                dist, object_mask, self.config.fallback_watershed_min_distance, box
            )
            n_splits = int(local_labels.max())
            if n_splits <= 1 or n_splits > self.config.max_split_objects:
                continue

            output_box = output_labels[box]
            output_box[object_mask] = 0
            split_pixels = local_labels > 0
            output_box[split_pixels] = local_labels[split_pixels] + next_label
            next_label = int(output_labels.max())

        return output_labels

    def _watershed_local_split(
        self,
        dist: np.ndarray,
        mask_bool: np.ndarray,
        min_distance: int,
        box: tuple[slice, slice] | None = None,
    ) -> np.ndarray:
        """Watershed-split one object on its bounding box.

        `mask_bool` is the object's mask over `box` of the frame (the whole frame if box is None)
        and the returned labels cover the same box. The result equals running on the full frame.
        The one thing a crop would change is peak_local_max's default border exclusion, which
        ignores the object's pixels within `min_distance` of the FRAME edge when it picks the
        region to search; that is reproduced here explicitly.
        """
        if box is None:
            box = (slice(0, dist.shape[0]), slice(0, dist.shape[1]))
        if not np.any(mask_bool):
            return np.zeros_like(mask_bool, dtype=np.int32)

        local_dist = dist[box].copy()
        local_dist[~mask_bool] = 0

        coordinates = np.empty((0, 2), dtype=int)
        searchable = mask_bool.copy()
        if min_distance > 0:
            frame_rows, frame_cols = dist.shape
            rows = np.arange(box[0].start, box[0].stop)
            cols = np.arange(box[1].start, box[1].stop)
            searchable[(rows < min_distance) | (rows >= frame_rows - min_distance), :] = False
            searchable[:, (cols < min_distance) | (cols >= frame_cols - min_distance)] = False
        if np.any(searchable):
            row_hits = np.flatnonzero(searchable.any(axis=1))
            col_hits = np.flatnonzero(searchable.any(axis=0))
            roi = (
                slice(int(row_hits[0]), int(row_hits[-1]) + 1),
                slice(int(col_hits[0]), int(col_hits[-1]) + 1),
            )
            coordinates = feature.peak_local_max(
                local_dist[roi],
                min_distance=min_distance,
                labels=mask_bool[roi].astype(np.uint8),
                exclude_border=False,
                threshold_abs=0.0,
            )
            coordinates = coordinates + np.array([roi[0].start, roi[1].start])

        markers = np.zeros(mask_bool.shape, dtype=np.int32)
        for marker_id, (row, col) in enumerate(coordinates, start=1):
            markers[row, col] = marker_id

        if markers.max() == 0:
            return np.zeros(mask_bool.shape, dtype=np.int32)

        return segmentation.watershed(-local_dist, markers, mask=mask_bool)

    @staticmethod
    def _compute_efd_coefficients(
        label_image: np.ndarray,
        label_value: int,
        bbox: tuple[int, int, int, int] | None = None,
    ) -> dict[str, float]:
        """Fit an order-3 elliptic Fourier descriptor to a droplet's smoothed boundary.

        Smoothing (7x7 open+close) is applied before contour extraction because the raw
        watershed boundary can carry a spurious thin "finger" where a touching neighbor's
        pixels get mis-assigned during a collision; low-order EFD alone already suppresses
        this, and smoothing first makes the fit slightly cleaner still.

        When `bbox` (min_row, min_col, max_row, max_col) is given, the mask is built and
        smoothed on that box plus a margin instead of the full frame, and the contour is shifted
        back to full-frame coordinates BEFORE the fit. Forgetting that shift is the coordinate
        offset bug hit earlier; tests/test_detection_fast_equivalence.py guards it.
        """
        nan_result = {name: float("nan") for name in schema.EFD_COLUMNS}

        row_offset = col_offset = 0
        if bbox is not None:
            row_offset = max(0, bbox[0] - _EFD_CROP_MARGIN_PX)
            col_offset = max(0, bbox[1] - _EFD_CROP_MARGIN_PX)
            label_image = label_image[
                row_offset : bbox[2] + _EFD_CROP_MARGIN_PX,
                col_offset : bbox[3] + _EFD_CROP_MARGIN_PX,
            ]

        mask = (label_image == label_value).astype(np.uint8)
        smoothed = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _EFD_SMOOTHING_KERNEL)
        smoothed = cv2.morphologyEx(smoothed, cv2.MORPH_CLOSE, _EFD_SMOOTHING_KERNEL)
        if not np.any(smoothed):
            # Opening erased a droplet smaller than the smoothing kernel; fall back to
            # the raw (unsmoothed) mask rather than losing the descriptor entirely.
            smoothed = mask
            if not np.any(smoothed):
                return nan_result

        contours, _ = cv2.findContours(smoothed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return nan_result
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
        contour += (col_offset, row_offset)  # contour points are (x, y) = (col, row)
        if len(contour) < 2 * EFD_ORDER + 1:
            return nan_result

        try:
            coeffs = pyefd.elliptic_fourier_descriptors(contour, order=EFD_ORDER, normalize=False)
            locus_x, locus_y = pyefd.calculate_dc_coefficients(contour)
        except Exception:
            return nan_result

        result: dict[str, float] = {}
        for harmonic in range(EFD_ORDER):
            a, b, c, d = coeffs[harmonic]
            n = harmonic + 1
            result[f"efd_a{n}"] = float(a)
            result[f"efd_b{n}"] = float(b)
            result[f"efd_c{n}"] = float(c)
            result[f"efd_d{n}"] = float(d)
        result[schema.EFD_LOCUS_X] = float(locus_x)
        result[schema.EFD_LOCUS_Y] = float(locus_y)
        return result

    def _extract_features(self, label_image: np.ndarray, frame_id: int) -> pd.DataFrame:
        rows: list[dict[str, float | int]] = []
        for region in measure.regionprops(label_image):
            if region.area == 0:
                continue

            minr, minc, maxr, maxc = region.bbox
            width = maxc - minc
            height = maxr - minr
            area = int(region.area)
            centroid_y, centroid_x = region.centroid
            perimeter = float(region.perimeter or 0.0)
            circularity = float(4 * math.pi * area / perimeter**2) if perimeter > 0 else float("nan")
            aspect_ratio = float(width / height) if height > 0 else float("nan")
            equivalent_radius = math.sqrt(area / math.pi) if area > 0 else 0.0
            solidity = float(region.solidity) if hasattr(region, "solidity") else float("nan")
            efd_features = self._compute_efd_coefficients(label_image, region.label, region.bbox)

            rows.append(
                {
                    schema.FRAME: frame_id,
                    schema.LABEL: int(region.label),
                    schema.CENTROID_X: float(centroid_x),
                    schema.CENTROID_Y: float(centroid_y),
                    schema.AREA: area,
                    schema.BBOX_X: int(minc),
                    schema.BBOX_Y: int(minr),
                    schema.BBOX_W: int(width),
                    schema.BBOX_H: int(height),
                    schema.EQUIVALENT_RADIUS: equivalent_radius,
                    schema.PERIMETER: perimeter,
                    schema.CIRCULARITY: circularity,
                    schema.ASPECT_RATIO: aspect_ratio,
                    schema.SOLIDITY: solidity,
                    **efd_features,
                }
            )

        return pd.DataFrame(rows)

    def _render_debug_frame(self, frame_bgr: np.ndarray, detections: pd.DataFrame) -> np.ndarray:
        debug_frame = frame_bgr.copy()
        for _, row in detections.iterrows():
            x = int(row[schema.BBOX_X])
            y = int(row[schema.BBOX_Y])
            w = int(row[schema.BBOX_W])
            h = int(row[schema.BBOX_H])
            centroid = (int(row[schema.CENTROID_X]), int(row[schema.CENTROID_Y]))
            label_text = str(int(row[schema.LABEL]))

            cv2.rectangle(debug_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(debug_frame, centroid, 3, (0, 0, 255), -1)
            cv2.putText(
                debug_frame,
                label_text,
                (x, max(0, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return debug_frame
